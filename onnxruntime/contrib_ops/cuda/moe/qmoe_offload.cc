#if defined(_MSC_VER)
#pragma warning(disable : 4996)
#endif

#ifndef BUILD_CUDA_EP_AS_PLUGIN
#include "core/providers/shared_library/provider_api.h"
#endif
#include "contrib_ops/cuda/moe/qmoe_offload.h"
#include "contrib_ops/cuda/cuda_session_options.h"
#include "contrib_ops/cuda/moe/moe_quantization.h"
#include "contrib_ops/cuda/moe/qmoe_background_services.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_M_AMD64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

#if defined(__linux__)
#include <nvtx3/nvToolsExt.h>
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "core/common/safeint.h"
#include "core/platform/threadpool.h"
#include "core/providers/cuda/decode_active_rows.h"
#include "contrib_ops/cuda/llm/common/env_utils.h"
#include "contrib_ops/cuda/moe/qmoe_kernels.h"
#include "contrib_ops/cuda/moe/moe_packed_cpu.h"
#include "contrib_ops/cuda/moe/qmoe_offload_plan.h"
#include "contrib_ops/cuda/moe/qmoe_row_tiling.h"
#include "contrib_ops/cuda/moe/qmoe_spin_pool.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_util_kernels.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv_fp4.h"
#include "contrib_ops/cuda/bert/wide_residual_norm_impl.h"

#ifndef BUILD_CUDA_EP_AS_PLUGIN
#include "core/mlas/inc/mlas.h"
#if defined(_M_AMD64) || defined(__x86_64__)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

// Satisfy MlasPlatformAvx512Supported() in the shared-provider bridge build so linking
// qmoe_shared_layout from onnxruntime_mlas does not pull in platform.cpp/threading.cpp
// (which reference onnxruntime_common's ThreadPool symbols not exported to shared providers).
bool MLASCALL MlasPlatformAvx512Supported(void) {
#if defined(_M_AMD64) || defined(__x86_64__)
  unsigned cpuid0[4]{0, 0, 0, 0};
  unsigned cpuid1[4]{0, 0, 0, 0};
#if defined(_MSC_VER)
  __cpuid(reinterpret_cast<int*>(cpuid0), 0);
  if (cpuid0[0] < 7u) return false;
  __cpuid(reinterpret_cast<int*>(cpuid1), 1);
#else
  __cpuid(0, cpuid0[0], cpuid0[1], cpuid0[2], cpuid0[3]);
  if (cpuid0[0] < 7u) return false;
  __cpuid(1, cpuid1[0], cpuid1[1], cpuid1[2], cpuid1[3]);
#endif
  constexpr unsigned kLeaf1EcxMask = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 29);
  if ((cpuid1[2] & kLeaf1EcxMask) != kLeaf1EcxMask) return false;
  uint64_t xcr0 = 0;
#if defined(_MSC_VER)
  xcr0 = _xgetbv(0);
#else
  uint32_t eax = 0, edx = 0;
  __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
  xcr0 = (static_cast<uint64_t>(edx) << 32) | eax;
#endif
  if ((xcr0 & 0xE6u) != 0xE6u) return false;
  unsigned cpuid7[4]{0, 0, 0, 0};
#if defined(_MSC_VER)
  __cpuidex(reinterpret_cast<int*>(cpuid7), 7, 0);
#else
  __cpuid_count(7, 0, cpuid7[0], cpuid7[1], cpuid7[2], cpuid7[3]);
#endif
  constexpr unsigned kLeaf7EbxMask = (1u << 5) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
  return (cpuid7[1] & kLeaf7EbxMask) == kLeaf7EbxMask;
#else
  return false;
#endif
}
#endif

namespace onnxruntime::contrib::cuda {

using namespace onnxruntime::cuda;
namespace ck = onnxruntime::llm::kernels::cutlass_kernels;
namespace gemv = onnxruntime::llm::kernels::moe_gemv;

namespace {
ck::ActivationParams BuildRunnerActivationParams(ck::ActivationType activation_type,
                                                 float alpha,
                                                 float beta,
                                                 float limit,
                                                 int swiglu_fusion,
                                                 bool is_situ) {
  ck::ActivationParams params(activation_type);
  params.alpha = alpha;
  params.beta = beta;
  params.limit = limit;
  params.swiglu_fusion = swiglu_fusion;
  params.is_situ = is_situ;
  return params;
}

// MXFP4 relu2 expert pair on N-packed [slot, K, N/2] banks: plain FC1 GEMV (width I), clamped relu2 in place, FC2 GEMV.
// act holds one gathered row per route and expert_map gives each route's bank slot (negative slots are skipped).
template <typename T>
Status LaunchMxfp4Relu2ExpertPair(const void* act, const uint8_t* fc1_w, const uint8_t* fc1_s, const float* fc1_g,
                                  const uint8_t* fc2_w, const uint8_t* fc2_s, const float* fc2_g, void* inter_buf,
                                  void* out, const int* expert_map, int num_slots, int routes, int inter, int hidden,
                                  int sm, float relu2_clamp, cudaStream_t stream) {
  gemv::launch_moe_gemv_fp4_symmetric<T>(
      static_cast<const T*>(act), fc1_w, nullptr, fc1_s, fc1_g, nullptr, static_cast<T*>(inter_buf), nullptr,
      expert_map, num_slots, routes, inter, hidden, 32, sm, gemv::MoeGemvConfig::kDefault, false, true, stream,
      /*weights_row_major*/ false, false);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  ORT_RETURN_IF_ERROR(LaunchSquaredRelu<T>(stream, static_cast<const T*>(inter_buf), static_cast<T*>(inter_buf),
                                           static_cast<int64_t>(routes) * inter, relu2_clamp));
  gemv::launch_moe_gemv_fp4_symmetric<T>(
      static_cast<const T*>(inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr, static_cast<T*>(out), nullptr,
      expert_map, num_slots, routes, hidden, inter, 32, sm, gemv::MoeGemvConfig::kDefault, false, true, stream,
      /*weights_row_major*/ false, false);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

// LaunchMxfp4Relu2ExpertPair for the async decode path, whose hit routes read their token's row of `input` in place:
// route r reads row row_of_route[r] % rows. Routes with a negative slot are skipped (their rows stay unwritten).
template <typename T>
Status LaunchMxfp4Relu2HitRoutes(const void* input, const int* row_of_route, int rows, const uint8_t* fc1_w,
                                 const uint8_t* fc1_s, const float* fc1_g, const uint8_t* fc2_w, const uint8_t* fc2_s,
                                 const float* fc2_g, void* inter_buf, void* out, const int* expert_map, int num_slots,
                                 int routes, int inter, int hidden, int sm, float relu2_clamp, cudaStream_t stream) {
  gemv::launch_moe_gemv_fp4_raw_n_packed_rows<T>(
      static_cast<const T*>(input), fc1_w, fc1_s, fc1_g, static_cast<T*>(inter_buf), expert_map, num_slots, routes,
      inter, hidden, 32, row_of_route, rows, sm, stream);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  ORT_RETURN_IF_ERROR(LaunchSquaredRelu<T>(stream, static_cast<const T*>(inter_buf), static_cast<T*>(inter_buf),
                                           static_cast<int64_t>(routes) * inter, relu2_clamp));
  gemv::launch_moe_gemv_fp4_symmetric<T>(
      static_cast<const T*>(inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr, static_cast<T*>(out), nullptr,
      expert_map, num_slots, routes, hidden, inter, 32, sm, gemv::MoeGemvConfig::kDefault, false, true, stream,
      /*weights_row_major*/ false, false);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

// Columns [n_begin, n_end) of an MXFP4 expert matrix in the relu2 N-packed layout ([k, n/2] codes, [n, k/32] E8M0)
// against `rows` FP32 rows of x; `relu2` rounds the products to the activation type and applies the soft-capped relu2
// of the GPU path. out points at column n_begin of its first row.
void Mxfp4NPackedCpuRange(const uint8_t* w, const uint8_t* s, float g, int k, int n, const float* x, int rows,
                          int x_ld, float* out, int out_ld, int n_begin, int n_end, bool relu2, float softcap,
                          bool is_bf16) {
#if ORT_MOE_PACKED_CPU_X86_64
  static const bool has_avx512 = moe_packed_cpu::CpuHasAvx512Vnni();
  // qmoe_shared::CpuHasAvx512() is false under ORT_QMOE_CPU_DISABLE_AVX512=1, which makes MXFP4 cold experts scalar.
  if (has_avx512 && qmoe_shared::CpuHasAvx512() && k % 32 == 0 && k <= 8192 && n % 64 == 0 && n_begin % 64 == 0 &&
      n_end % 64 == 0) {
    if (relu2) {
      moe_packed_cpu::Mxfp4NPackedRelu2Avx512(w, s, g, k, n, x, rows, x_ld, out, out_ld, n_begin, n_end, softcap,
                                              is_bf16);
    } else {
      moe_packed_cpu::Mxfp4NPackedGemvAvx512(w, s, g, k, n, x, rows, x_ld, out, out_ld, n_begin, n_end);
    }
    return;
  }
#endif
  const int k_blocks = k / 32;
  const size_t row_bytes = static_cast<size_t>(n) / 2;
  const auto round_act = [is_bf16](float v) {
    return is_bf16 ? qmoe_shared::BFloat16ToFloat(qmoe_shared::FloatToBFloat16(v))
                   : qmoe_shared::HalfToFloat(qmoe_shared::FloatToHalf(v));
  };
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * x_ld;
    float* yr = out + static_cast<size_t>(r) * out_ld;
    for (int c = n_begin; c < n_end; ++c) {
      float acc = 0.0f;
      for (int kb = 0; kb < k_blocks; ++kb) {
        // relu2 rounds the block scale and each scaled weight to the activation type, as the GPU path does.
        const float scale = qmoe_shared::DecodeFloat8E8M0(s[static_cast<size_t>(c) * k_blocks + kb]) * g;
        const float block_scale = relu2 ? round_act(scale) : scale;
        float part = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
          const int kr = kb * 32 + kk;
          const uint8_t byte = w[static_cast<size_t>(kr) * row_bytes + c / 2];
          const float fp4 = qmoe_shared::DecodeFp4E2M1((c & 1) ? (byte >> 4) : (byte & 0x0f));
          part += (relu2 ? round_act(fp4 * block_scale) : fp4) * xr[kr];
        }
        acc += relu2 ? part : part * scale;
      }
      if (relu2) {
        float t = round_act(acc);
        if (softcap > 0.0f) t = softcap * std::tanh(t / softcap);
        t = std::max(t, 0.0f);
        acc = round_act(t * t);
      }
      yr[c - n_begin] = acc;
    }
  }
}

#if defined(_WIN32)
// Bank pages LockCpuExpertPages locked across the process, and the working-set minimum it added for them.
std::mutex g_cpu_expert_lock_mutex;
size_t g_cpu_expert_locked_bytes = 0;
size_t g_cpu_expert_lock_ws_added = 0;

// Locks file-mapped expert bank ranges on a background thread: PrefetchVirtualMemory queues each request's reads, then
// VirtualLock maps and pins its pages. A node cancels its queued requests (and waits for a running one) before it
// releases the banks.
class CpuExpertPageLocker final {
 public:
  static CpuExpertPageLocker& Instance() {
    static CpuExpertPageLocker* instance = new CpuExpertPageLocker();  // outlives static destruction
    return *instance;
  }

  void Post(const void* owner, std::vector<WIN32_MEMORY_RANGE_ENTRY>&& ranges) {
    if (ranges.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!worker_.joinable()) {
      stop_ = false;
      worker_ = std::thread([this] { Loop(); });
    }
    queue_.push_back({owner, std::move(ranges)});
    cv_.notify_one();
  }

  void Cancel(const void* owner) {
    std::unique_lock<std::mutex> lock(mutex_);
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [owner](const Request& r) { return r.owner == owner; }),
                 queue_.end());
    idle_cv_.wait(lock, [&] { return running_ != owner; });
  }

  void Shutdown() noexcept {
    std::thread worker;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      queue_.clear();
      worker.swap(worker_);
    }
    cv_.notify_all();
    if (worker.joinable()) worker.join();
  }

 private:
  struct Request {
    const void* owner;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
  };

  void Loop() {
    for (;;) {
      Request request;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        request = std::move(queue_.front());
        queue_.pop_front();
        running_ = request.owner;
      }
      static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), static_cast<ULONG_PTR>(request.ranges.size()),
                                              request.ranges.data(), 0));
      for (const auto& range : request.ranges) static_cast<void>(VirtualLock(range.VirtualAddress, range.NumberOfBytes));
      {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = nullptr;
      }
      idle_cv_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  std::deque<Request> queue_;
  const void* running_ = nullptr;
  bool stop_ = false;
  std::thread worker_;
};

// VirtualLock holds at most the process's minimum working set: raise it (in steps of at least 4 GiB) to cover
// `locked_target` bytes. Callers hold g_cpu_expert_lock_mutex.
bool EnsureWorkingSetMinimumFor(size_t locked_target) noexcept {
  if (locked_target <= g_cpu_expert_lock_ws_added) return true;
  static std::once_flag privilege_once;
  std::call_once(privilege_once, [] {
    // The privilege is usually held but disabled; raising the working-set minimum needs it enabled.
    HANDLE token = nullptr;
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
      TOKEN_PRIVILEGES tp{};
      tp.PrivilegeCount = 1;
      if (LookupPrivilegeValueW(nullptr, L"SeIncreaseWorkingSetPrivilege", &tp.Privileges[0].Luid)) {
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        static_cast<void>(AdjustTokenPrivileges(token, FALSE, &tp, 0, nullptr, nullptr));
      }
      CloseHandle(token);
    }
  });
  const size_t add = std::max(locked_target - g_cpu_expert_lock_ws_added, size_t{4} << 30);
  SIZE_T min_ws = 0, max_ws = 0;
  DWORD flags = 0;
  if (!GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min_ws, &max_ws, &flags)) return false;
  const SIZE_T new_min = min_ws + add;
  const SIZE_T new_max = std::max<SIZE_T>(max_ws, new_min + (SIZE_T{1} << 30));
  if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), new_min, new_max,
                                  QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
    return false;
  }
  g_cpu_expert_lock_ws_added += add;
  return true;
}
#endif

std::atomic<int64_t> g_last_end_ns{0};
std::atomic<int64_t> g_step_start_ns{0}, g_step_end_ns{0};
std::atomic<uint64_t> g_gap_in_ns{0}, g_gap_in_n{0}, g_gap_out_ns{0}, g_gap_out_n{0};
std::atomic<uint64_t> g_t1_ns{0}, g_t2_ns{0}, g_t3_ns{0}, g_inter_n{0};

}  // namespace

namespace {

// Unified bounded CPU expert service (v3 Section 8.3 / F9, F16).
std::atomic<qmoe::SpinPool*> g_shared_spin_pool_ptr{nullptr};

// QMoEOffload backends alive in this process. The background services only shut down while it is zero.
std::atomic<int> g_live_offload_backends{0};

qmoe::SpinPool& SharedSpinPool(int threads);

template <typename Function>
void OffloadParallelFor(OpKernelContext* context, ptrdiff_t count, Function& function) {
  // Keyed on BUILD_CUDA_EP_AS_PLUGIN, not ORT_USE_EP_API_ADAPTERS: in-tree builds can define the latter globally,
  // but only the CUDA plugin target uses the adapter OpKernelInfo/OpKernelContext types.
#ifdef BUILD_CUDA_EP_AS_PLUGIN
  context->ParallelFor(
      [](void* data, size_t task) {
        (*static_cast<Function*>(data))(static_cast<ptrdiff_t>(task));
      },
      static_cast<size_t>(count), &function);
#else
  ORT_UNUSED_PARAMETER(context);
  SharedSpinPool(std::clamp(qmoe::DiscoverPhysicalCoreCount(), 1, 64)).ParallelFor(count, function, 1);
#endif
}

constexpr int kGroupedMoeMinRows =
    static_cast<int>(onnxruntime::llm::kernels::moe_gemv::kMaxProfiledExpandedRows) + 1;

size_t AddSlab(size_t bytes, size_t& total) {
  const size_t offset = (SafeInt<size_t>(total) + 255) / 256 * 256;
  total = SafeInt<size_t>(offset) + bytes;
  return offset;
}

// Host copy of expert weights into the pinned staging that a DMA reads next. Prefill streaming is bound by this copy,
// which shares DRAM with that DMA: non-temporal stores skip the read-for-ownership of every destination line, so a
// staged byte costs three DRAM transfers instead of four, and keep the staging out of the caches.
void CopyToPinnedStaging(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
#if defined(_M_AMD64) || defined(__x86_64__)
  if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
      const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
      const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
      const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32));
      const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48));
      _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), a);
      _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 16), b);
      _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 32), c);
      _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 48), d);
    }
    if (i < bytes) std::memcpy(dst + i, src + i, bytes - i);
    // Non-temporal stores are weakly ordered: drain them before the caller enqueues the DMA that reads them.
    _mm_sfence();
    return;
  }
#endif
  std::memcpy(dst, src, bytes);
}

struct StreamScratchShape {
  int hidden_size;
  int inter_size;
  int num_experts;
  int top_k;
  int min_rows;
  bool has_bias;
  bool stage_scales;
  std::array<size_t, 6> bank_bytes;
};

struct StreamTileWave {
  int tile;
  int wave;
};

// Mirrors the streaming layout that ComputeShared plans for a call filling a whole tile: GPU scratch, pinned
// scratch and the double-buffered landing slabs. The optional CUTLASS workspace is excluded because the runner
// shrinks its capacity or falls back to GEMV when it does not fit. Keep this in sync with ComputeShared.
bool StreamScratchFits(const StreamScratchShape& shape, StreamTileWave tile_wave, size_t gpu_limit, size_t pinned_limit) {
  constexpr size_t kElemSize = sizeof(uint16_t);
  const int route_cap = SafeInt<int>(tile_wave.tile) * shape.top_k;
  const int route_slots = std::max(route_cap, kGroupedMoeMinRows);
  const int wave_route_slots = std::min(route_slots, 4096);
  const int cpu_row_cap = std::min(route_cap, (shape.min_rows - 1) * shape.num_experts);
  const int wave_groups = (shape.num_experts + tile_wave.wave - 1) / tile_wave.wave;
  const size_t route_bytes = SafeInt<size_t>(route_slots) * sizeof(int);
  const size_t contribution_bytes = SafeInt<size_t>(route_cap) * shape.hidden_size * kElemSize;
  const size_t cpu_row_bytes = SafeInt<size_t>(std::max(cpu_row_cap, 1)) * shape.hidden_size * kElemSize;
  const size_t wave_row_bytes = SafeInt<size_t>(wave_route_slots) * shape.hidden_size * kElemSize;
  const size_t inter_bytes = SafeInt<size_t>(wave_route_slots) * shape.inter_size * kElemSize;
  const size_t meta_bytes = SafeInt<size_t>(route_slots + wave_groups * kGroupedMoeMinRows) * sizeof(int);

  size_t gpu_bytes = 0;
  for (int slab = 0; slab < 4; ++slab) AddSlab(route_bytes, gpu_bytes);  // scales, indices, unit scales, identity
  AddSlab(contribution_bytes, gpu_bytes);
  if (shape.has_bias) AddSlab(contribution_bytes, gpu_bytes);
  for (int slab = 0; slab < 3; ++slab) AddSlab(route_bytes, gpu_bytes);  // hit ids, hit compact, cpu ids
  AddSlab(SafeInt<size_t>(wave_route_slots) * sizeof(int), gpu_bytes);   // permutation
  AddSlab(wave_row_bytes, gpu_bytes);                                    // gathered
  AddSlab(wave_row_bytes, gpu_bytes);                                    // wave output
  AddSlab(inter_bytes, gpu_bytes);
  AddSlab(cpu_row_bytes, gpu_bytes);
  AddSlab(meta_bytes, gpu_bytes);  // stream ids
  AddSlab(meta_bytes, gpu_bytes);  // stream compact

  size_t pinned_bytes = 0;
  AddSlab(route_bytes, pinned_bytes);                                                      // indices
  AddSlab(tile_wave.tile, pinned_bytes);                                                   // phases
  AddSlab(SafeInt<size_t>(tile_wave.tile) * shape.hidden_size * kElemSize, pinned_bytes);  // input rows
  AddSlab(cpu_row_bytes, pinned_bytes);                                                    // cpu results
  for (int slab = 0; slab < 3; ++slab) AddSlab(route_bytes, pinned_bytes);                 // hit ids, hit compact, cpu ids
  AddSlab(meta_bytes, pinned_bytes);                                                       // stream ids
  AddSlab(meta_bytes, pinned_bytes);                                                       // stream compact
  if (shape.stage_scales) {
    AddSlab(SafeInt<size_t>(2) * tile_wave.wave * (shape.bank_bytes[2] + shape.bank_bytes[3]), pinned_bytes);
  }

  size_t landing_bytes = 0;
  for (int buffer = 0; buffer < 2; ++buffer) {
    for (const size_t bank_bytes : shape.bank_bytes) {
      AddSlab(SafeInt<size_t>(bank_bytes) * tile_wave.wave, landing_bytes);
    }
  }
  return pinned_bytes <= pinned_limit && SafeInt<size_t>(gpu_bytes) + landing_bytes <= gpu_limit;
}

// Picks the largest tile, then the largest wave, that fits, halving from the requested values down to the
// floors. A smaller tile saves more transfer passes than a larger wave saves launches, so it is kept first.
// When nothing fits it returns the floors and lets ComputeShared report the limit error.
StreamTileWave FitStreamTileAndWave(const StreamScratchShape& shape, StreamTileWave requested, StreamTileWave floors,
                                    size_t gpu_limit, size_t pinned_limit) {
  for (int tile = requested.tile;; tile = std::max(tile / 2, floors.tile)) {
    for (int wave = requested.wave;; wave = std::max(wave / 2, floors.wave)) {
      if (StreamScratchFits(shape, {tile, wave}, gpu_limit, pinned_limit)) return {tile, wave};
      if (wave == floors.wave) break;
    }
    if (tile == floors.tile) break;
  }
  return floors;
}

qmoe::SpinPoolRegistry& SharedSpinPools() {
  static qmoe::SpinPoolRegistry registry;
  return registry;
}

int SharedPoolDecodeSpinUs() {
  static const int spin_us =
      std::max(0, ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_POOL_SPIN_US", 15000));
  return spin_us;
}

qmoe::SpinPool& SharedSpinPool(int threads) {
  const int eff_threads = std::clamp(threads, 1, 256);
  qmoe::SpinPool* fast = g_shared_spin_pool_ptr.load(std::memory_order_acquire);
  if (fast != nullptr && fast->ThreadCount() == eff_threads) {
    return *fast;
  }
  qmoe::SpinPool& pool = SharedSpinPools().GetOrCreate(eff_threads, [](int pool_threads) {
    const int default_spin_us = SharedPoolDecodeSpinUs();
    qmoe::CpuBudgetGroup::Default().ConfigureDecodeSpinUs(default_spin_us);
    return std::make_unique<qmoe::SpinPool>(pool_threads, default_spin_us);
  });
  g_shared_spin_pool_ptr.store(&pool, std::memory_order_release);
  return pool;
}

// Joins the shared pools' workers. Only valid while no QMoE kernel is running; later requests rebuild the pools.
void ShutdownSharedSpinPools() noexcept {
  g_shared_spin_pool_ptr.store(nullptr, std::memory_order_release);
  SharedSpinPools().Shutdown();
}

bool IsStickyCudaContextError(cudaError_t err) noexcept {
  return err != cudaSuccess && err != cudaErrorNotReady && err != cudaErrorCudartUnloading;
}

// ScopedExpertLease barrier: the pin on a host-cache entry may only drop once the copies queued on `stream` that read
// from it have finished.
bool SynchronizeStreamBarrier(void* stream) noexcept {
  return cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess;
}

// A session scope token is the address of the session's QMoESessionController (see SharedLayerCache::session_scope);
// the prefill controls the application supplies per Run() live on it rather than in the process environment.
onnxruntime::cuda::QMoERunControls* RunControlsOf(const void* session_scope) noexcept {
  if (session_scope == nullptr) return nullptr;
  auto* controller = static_cast<onnxruntime::cuda::QMoESessionController*>(const_cast<void*>(session_scope));
  return &controller->RunControls();
}

inline bool IsInQMoEWarmup(const void* session_scope) noexcept {
  const auto* controls = RunControlsOf(session_scope);
  return controls != nullptr && controls->InWarmup();
}

inline bool ConsumeQMoEPrefillNewTurn(const void* session_scope) noexcept {
  auto* controls = RunControlsOf(session_scope);
  return controls != nullptr && controls->ConsumePrefillNewTurn();
}

// The pending-trim state belongs to the session that warmed up, so another session's live run cannot consume it.
inline void MarkQMoEWarmupTouchedHostPages(const void* session_scope) noexcept {
  if (session_scope == nullptr) return;
  static_cast<onnxruntime::cuda::QMoESessionController*>(const_cast<void*>(session_scope))
      ->MarkWarmupTouchedHostPages();
}

// Trims the process working set once, on the first live run after this session's warm-up touched cold-expert pages.
inline void MaybeTrimPostWarmupWorkingSet(const void* session_scope) noexcept {
  if (session_scope == nullptr) return;
  auto* controller = static_cast<onnxruntime::cuda::QMoESessionController*>(const_cast<void*>(session_scope));
  if (!controller->ConsumeWarmupTouchedHostPages()) return;
#if defined(_WIN32)
  MEMORYSTATUSEX mem_stat{};
  mem_stat.dwLength = sizeof(mem_stat);
  if (GlobalMemoryStatusEx(&mem_stat) && mem_stat.ullTotalPhys < (48ULL << 30)) {
    static_cast<void>(SetProcessWorkingSetSizeEx(
        GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1), 0));
  }
#endif
}

// Windows: pages a thread faults in carry the thread's memory priority, and low-priority standby pages are repurposed
// first. Prefill streams every cold expert of a long prompt through the file mapping once; faulting those pages at a low
// priority lets the memory manager keep the cold experts that decode reuses. ORT_QMOE_WIN_PREFILL_MEMPRIO selects the
// priority (1 = very low, the default .. 5 = normal); 0 leaves the thread priority unchanged.
inline int PrefillMemoryPriority() noexcept {
  static const int priority = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFILL_MEMPRIO", 1);
  return (priority >= 1 && priority <= 5) ? priority : 0;
}

// Memory priority of the prefill keep set (`QMoEOffload::PrefillKeepSet`): above streamed pages (1), so the keep set
// survives across prompt chunks without LRU thrashing, and below normal (5), so decode cold experts still win.
inline int PrefillKeepMemoryPriority() noexcept {
  static const int priority = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFILL_KEEP_MEMPRIO", 3);
  return (priority >= 1 && priority <= 5) ? priority : 0;
}

class ScopedPrefillMemoryPriority final {
 public:
  // `priority` 1..5 sets the calling thread's memory priority for the scope; 0 leaves it unchanged.
  explicit ScopedPrefillMemoryPriority(int priority = PrefillMemoryPriority()) noexcept {
#if defined(_WIN32)
    if (priority < 1 || priority > 5) return;
    if (GetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &orig_, sizeof(orig_)) == FALSE) return;
    MEMORY_PRIORITY_INFORMATION low{};
    low.MemoryPriority = static_cast<ULONG>(priority);
    active_ = SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &low, sizeof(low)) != FALSE;
#else
    ORT_UNUSED_PARAMETER(priority);
#endif
  }
  ~ScopedPrefillMemoryPriority() {
#if defined(_WIN32)
    if (active_) {
      static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &orig_, sizeof(orig_)));
    }
#endif
  }
  ScopedPrefillMemoryPriority(const ScopedPrefillMemoryPriority&) = delete;
  ScopedPrefillMemoryPriority& operator=(const ScopedPrefillMemoryPriority&) = delete;

 private:
#if defined(_WIN32)
  MEMORY_PRIORITY_INFORMATION orig_{};
  bool active_ = false;
#endif
};

#if defined(_WIN32)
using MappedPrefetchRanges = InlinedVector<WIN32_MEMORY_RANGE_ENTRY, 64>;

// Issues PrefetchVirtualMemory for file-mapped expert ranges across a small helper-thread pool so multiple layers'
// reads overlap at NVMe queue depth >= 3-4 while the caller's compute/staging starts immediately.
class MappedPrefetchService final {
 public:
  static MappedPrefetchService& Instance() {
    static MappedPrefetchService* instance = new MappedPrefetchService();  // outlives static destruction
    return *instance;
  }

  ~MappedPrefetchService() {
    if (state_) {
      {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->stop = true;
        state_->queue.clear();
      }
      state_->cv.notify_all();
    }
    for (auto& w : workers_) {
      if (w.joinable()) w.detach();
    }
  }

  void Post(MappedPrefetchRanges&& ranges, int memory_priority) {
    if (ranges.empty()) return;
    static const size_t num_workers = static_cast<size_t>(
        std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFETCH_WORKERS", 1), 1, 8));
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    if (!state_) {
      state_ = std::make_shared<State>();
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (workers_.empty()) {
      state_->stop = false;
      workers_.reserve(num_workers);
      for (size_t i = 0; i < num_workers; ++i) {
        auto st = state_;
        workers_.emplace_back([st] { Loop(st); });
      }
    }
    constexpr size_t kMaxQueued = 8;
    if (state_->queue.size() >= kMaxQueued) state_->queue.pop_front();
    state_->queue.push_back(Request{std::move(ranges), memory_priority});
    state_->cv.notify_one();
  }

  void Shutdown() noexcept {
    std::vector<std::thread> to_join;
    std::shared_ptr<State> retiring_state;
    {
      std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
      if (workers_.empty()) return;
      to_join.swap(workers_);
      // Detach this generation's State so a concurrent Post() creates fresh workers with a new State
      // and can never clear the retiring workers' stop flag before join() completes.
      retiring_state = std::move(state_);
      if (retiring_state) {
        {
          std::lock_guard<std::mutex> lock(retiring_state->mutex);
          retiring_state->stop = true;
          retiring_state->queue.clear();
        }
        retiring_state->cv.notify_all();
      }
    }
    for (auto& w : to_join) {
      if (w.joinable()) w.join();
    }
  }

 private:
  struct Request {
    MappedPrefetchRanges ranges;
    int memory_priority;
  };

  struct State {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Request> queue;
    bool stop = false;
  };

  MappedPrefetchService() = default;

  static void Loop(std::shared_ptr<State> state) {
    int current_priority = -1;
    for (;;) {
      Request request;
      {
        std::unique_lock<std::mutex> lock(state->mutex);
        state->cv.wait(lock, [&state] { return state->stop || !state->queue.empty(); });
        if (state->stop) return;
        request = std::move(state->queue.front());
        state->queue.pop_front();
      }
      const int priority = request.memory_priority > 0 ? request.memory_priority : MEMORY_PRIORITY_NORMAL;
      if (priority != current_priority) {
        MEMORY_PRIORITY_INFORMATION info{};
        info.MemoryPriority = static_cast<ULONG>(priority);
        static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &info, sizeof(info)));
        current_priority = priority;
      }
      static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), static_cast<ULONG_PTR>(request.ranges.size()),
                                              request.ranges.data(), 0));
    }
  }

  std::mutex lifecycle_mutex_;
  std::shared_ptr<State> state_;
  std::vector<std::thread> workers_;
};
#endif

inline int QMoEPrefillTotalTokens(const void* session_scope, int default_value) noexcept {
  const auto* controls = RunControlsOf(session_scope);
  return controls != nullptr ? controls->PrefillTotalTokens(default_value) : default_value;
}

class StreamDrain final {
 public:
  StreamDrain(cudaStream_t stream, bool& failed, std::shared_ptr<bool> completed = {})
      : stream_(stream), failed_(failed), completed_(std::move(completed)) {}
  ~StreamDrain() {
    if (pending_ && cudaStreamSynchronize(stream_) != cudaSuccess) {
      failed_ = true;
    }
    if (completed_ && !failed_) *completed_ = true;
  }
  cudaError_t Synchronize() {
    const auto error = cudaStreamSynchronize(stream_);
    failed_ = failed_ || error != cudaSuccess;
    return error;
  }
  cudaError_t Wait() {
    const auto error = Synchronize();
    pending_ = error != cudaSuccess;
    return error;
  }
  void Disarm() {
    pending_ = false;
    completed_.reset();
  }

 private:
  cudaStream_t stream_;
  bool& failed_;
  bool pending_ = true;
  std::shared_ptr<bool> completed_;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(StreamDrain);
};

// Row conversions between FP16/BF16 and FP32 delegate to qmoe_shared_layout (AVX-512 when supported by compiler and CPU, scalar otherwise).
void ActToFloatRow(const MLFloat16* source, float* destination, int count) {
  qmoe_shared::HalfBitsToFloatRow(reinterpret_cast<const uint16_t*>(source), destination, count);
}

void FloatToActRow(const float* source, MLFloat16* destination, int count) {
  qmoe_shared::FloatToHalfBitsRow(source, reinterpret_cast<uint16_t*>(destination), count);
}

void ActToFloatRow(const BFloat16* source, float* destination, int count) {
  qmoe_shared::BFloat16BitsToFloatRow(reinterpret_cast<const uint16_t*>(source), destination, count);
}

void FloatToActRow(const float* source, BFloat16* destination, int count) {
  qmoe_shared::FloatToBFloat16BitsRow(source, reinterpret_cast<uint16_t*>(destination), count);
}

}  // namespace

// Cross-layer prestaging of streamed FP4 experts into pinned memory. Without registered expert banks a streamed wave
// is first copied on the host into pinned staging while the DMA reads the previous wave, so each streamed byte costs
// three DRAM transfers at once (the copy's read and write and the DMA's read), which bounds long-prompt prefill. A layer
// that streams a large tile posts the next MoE layer's non-resident experts here. A worker copies them, in the order
// that layer streams them, into one pinned buffer while the GPU runs the layers in between. With device lookahead,
// the worker also submits the H2D transfers, so the receiving layer can read the weights on the GPU. The buffers
// hold one job at a time and are reused only after the previous job's reads have finished. One instance serves a
// session and allocates its buffers at load.
class QMoEStreamLookahead final {
 public:
  static constexpr int kBanks = 6;
  struct Job {
    const void* owner = nullptr;  // node the experts belong to; it cancels the job before releasing its banks
    int device_id = 0;
    int pool_threads = 0;  // copy on SharedSpinPool(pool_threads), or on the worker thread when 0
    int num_experts = 0;
    std::array<const uint8_t*, kBanks> sources{};  // bank b of expert e at sources[b] + e * bank_bytes[b]
    std::array<size_t, kBanks> bank_bytes{};
    std::vector<int32_t> experts;  // slot i holds experts[i]
  };

  static std::shared_ptr<QMoEStreamLookahead> ForScope(const void* scope) {
    static std::mutex mutex;
    static auto* instances = new std::map<const void*, std::weak_ptr<QMoEStreamLookahead>>();  // outlives exit
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = instances->begin(); it != instances->end();) {
      it = it->second.expired() ? instances->erase(it) : std::next(it);
    }
    auto& entry = (*instances)[scope];
    auto instance = entry.lock();
    if (!instance) {
      instance = std::make_shared<QMoEStreamLookahead>();
      entry = instance;
    }
    return instance;
  }

  QMoEStreamLookahead() = default;
  ~QMoEStreamLookahead() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      cancel_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    int prev_dev = -1;
    const bool restore_dev = device_id_ >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_;
    if (restore_dev) static_cast<void>(cudaSetDevice(device_id_));
    if (last_read_ != nullptr) {
      static_cast<void>(cudaEventSynchronize(last_read_));
      static_cast<void>(cudaEventDestroy(last_read_));
    }
    if (last_compute_read_ != nullptr) {
      static_cast<void>(cudaEventSynchronize(last_compute_read_));
      static_cast<void>(cudaEventDestroy(last_compute_read_));
    }
    if (device_stream_ != nullptr) {
      static_cast<void>(cudaStreamSynchronize(device_stream_));
      for (auto event : device_ready_) static_cast<void>(cudaEventDestroy(event));
      static_cast<void>(cudaStreamDestroy(device_stream_));
    }
    device_vmm_.reset();
    if (posted_ != nullptr) static_cast<void>(cudaEventDestroy(posted_));
    if (base_ != nullptr) {
      auto ledger = GetCudaHostPinnedMemoryBudget();
      if (ledger) ledger->BeginFreeAllocated(buffer_bytes_);
      if (session_budget_) session_budget_->BeginFree(buffer_bytes_);
      const bool ok = cudaFreeHost(base_) == cudaSuccess;
      if (ledger) ledger->FinishFreeAllocated(buffer_bytes_, ok);
      if (session_budget_) session_budget_->FinishFree(buffer_bytes_, ok);
    }
    static_cast<void>(cudaGetLastError());
    if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
  }

  // Main thread, once the DMAs that read the current job are queued on `copy_stream`: waits for the current job's
  // worker, then starts `job`. Returns false when nothing was posted.
  bool Post(Job&& job, cudaStream_t copy_stream) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (failed_ || base_ == nullptr || job.experts.empty()) return false;
    idle_cv_.wait(lock, [&] { return !running_.load(std::memory_order_acquire); });
    if (failed_) return false;  // the previous job hit a CUDA error
    if (posted_ == nullptr) {
      if (cudaEventCreateWithFlags(&posted_, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&last_read_, cudaEventDisableTiming) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        failed_ = true;
        return false;
      }
    }
    if (job.device_id != device_id_) return false;
    if (cudaEventRecord(posted_, copy_stream) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      failed_ = true;
      return false;
    }
    constexpr size_t kAlign = 256;
    size_t per_expert = 0;
    for (const size_t bytes : job.bank_bytes) per_expert += bytes;
    const size_t usable = buffer_bytes_ > kBanks * kAlign ? buffer_bytes_ - kBanks * kAlign : 0;
    int slots = per_expert == 0 ? 0 : static_cast<int>(std::min(job.experts.size(), usable / per_expert));
    if (slots == 0) return false;
    // The device buffer is used only while it is on loan from the expert caches (EndLoan), with this bank layout.
    device_job_ = device_slots_ > 0 && job.bank_bytes == device_bank_bytes_;
    if (device_job_) {
      slots = std::min(slots, device_slots_);
      const size_t batches = (static_cast<size_t>(slots) + kDeviceBatchExperts - 1) / kDeviceBatchExperts;
      device_ready_.reserve(batches);
      while (device_ready_.size() < batches) {
        cudaEvent_t event = nullptr;
        const auto err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        if (err != cudaSuccess) {
          std::fprintf(stderr, "QMoEOffload device lookahead event creation failed: %s\n", cudaGetErrorString(err));
          static_cast<void>(cudaGetLastError());
          device_job_ = false;
          break;
        }
        device_ready_.push_back(event);
      }
    }
    size_t offset = 0;
    for (int b = 0; b < kBanks; ++b) {
      bank_offset_[b] = offset;
      bank_bytes_[b] = job.bank_bytes[b];
      offset = (offset + static_cast<size_t>(slots) * job.bank_bytes[b] + kAlign - 1) / kAlign * kAlign;
    }
    slot_of_.assign(static_cast<size_t>(job.num_experts), -1);
    for (int s = 0; s < slots; ++s) slot_of_[static_cast<size_t>(job.experts[s])] = s;
    owner_ = job.owner;
    job_ = std::move(job);
    job_slots_ = slots;
    ready_.store(0, std::memory_order_relaxed);
    needed_set_.store(false, std::memory_order_relaxed);
    skipped_.store(0, std::memory_order_relaxed);
    cancel_.store(false, std::memory_order_relaxed);
    running_.store(true, std::memory_order_release);
    pending_ = true;
    if (!worker_.joinable()) worker_ = std::thread([this] { Loop(); });
    cv_.notify_one();
    return true;
  }

  // Stops `owner`'s job after its current batch and waits for the worker; its slots are not used afterwards.
  void Cancel(const void* owner) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (owner == nullptr || owner_ != owner) return;
    cancel_.store(true, std::memory_order_release);
    idle_cv_.wait(lock, [&] { return !running_.load(std::memory_order_acquire); });
    owner_ = nullptr;
  }

  // Allocates the buffer on the calling thread, once: at load, from the first eligible layer. Page-locking a large
  // buffer then reliably succeeds, while a failed cudaHostAlloc can leave the driver unable to map this process's later
  // pinned allocations (seen on Windows, where it then fails them with "resource already mapped"), so no allocation is
  // attempted while a prefill runs. A failure leaves prestaging off, and the waves keep their per-wave staging.
  // The host buffer is charged to both the session pinned budget (the explicit pinned_bytes limit) and the process
  // ledger; when either lacks headroom, prestaging stays off.
  //
  // With ORT_QMOE_STREAM_LOOKAHEAD_DEVICE=1 it also reserves the address range of a device buffer of the same size for
  // experts with `bank_bytes`, without backing it: the first prefill maps it (see MapDevice), mostly from pages of the
  // session's GPU expert caches, and new pages are charged to `budget`.
  void Allocate(size_t bytes, int device_id, const std::array<size_t, kBanks>& bank_bytes,
                std::shared_ptr<CudaDeviceMemoryBudget> session_budget, std::shared_ptr<SessionBudgetAccount> budget) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (base_ != nullptr || failed_ || bytes == 0) return;
    device_id_ = device_id;
    auto ledger = GetCudaHostPinnedMemoryBudget();
    CudaDeviceMemoryBudget::Reservation session_reservation;
    CudaDeviceMemoryBudget::Reservation reservation;
    try {
      if (session_budget) session_reservation = session_budget->Reserve(bytes);
      if (ledger) reservation = ledger->ReserveAllocated(bytes);
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "QMoEOffload stream lookahead off: pinned budget: %s\n", ex.what());
      failed_ = true;
      return;
    }
    uint8_t* buffer = nullptr;
    const cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&buffer), bytes, cudaHostAllocPortable);
    if (err != cudaSuccess || buffer == nullptr) {
      static_cast<void>(cudaGetLastError());
      std::fprintf(stderr, "QMoEOffload stream lookahead off: cudaHostAlloc(%zu MiB) failed: %s\n", bytes >> 20,
                   cudaGetErrorString(err));
      failed_ = true;
      return;
    }
    if (session_reservation.Active()) session_reservation.Commit();
    if (reservation.Active()) reservation.Commit();
    base_ = buffer;
    buffer_bytes_ = bytes;
    session_budget_ = std::move(session_budget);
    if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_LOOKAHEAD_DEVICE", 0) != 1) return;

    size_t per_expert = 0;
    for (const size_t b : bank_bytes) per_expert += b;
    const size_t usable = bytes > kBanks * 256 ? bytes - kBanks * 256 : 0;
    const int max_slots = per_expert == 0 ? 0 : static_cast<int>(usable / per_expert);
    if (max_slots == 0) return;
    auto device_err = cudaStreamCreateWithFlags(&device_stream_, cudaStreamNonBlocking);
    if (device_err == cudaSuccess) {
      device_err = cudaEventCreateWithFlags(&last_compute_read_, cudaEventDisableTiming);
    }
    if (device_err != cudaSuccess) {
      std::fprintf(stderr, "QMoEOffload device lookahead off: %s\n", cudaGetErrorString(device_err));
      static_cast<void>(cudaGetLastError());
      return;
    }
    device_vmm_ = onnxruntime::cuda::CudaVmmMultiBankBuffer::TryCreate(
        device_id, bank_bytes.data(), bank_bytes.size(), max_slots, /*min_slots=*/0, std::move(budget),
        /*initial_slots=*/0);
    if (!device_vmm_) {
      std::fprintf(stderr, "QMoEOffload device lookahead off: no CUDA VMM reservation for %d experts\n", max_slots);
      return;
    }
    device_base_ = device_vmm_->BasePtr();
    device_bank_bytes_ = bank_bytes;
    for (int b = 0; b < kBanks; ++b) device_bank_offset_[b] = device_vmm_->BankOffset(static_cast<size_t>(b));
  }

  // Device lookahead loan, on the main thread (QMoEOffload::BorrowStreamLookahead / ReturnStreamLookahead). The
  // device buffer is mapped once, at the first prefill, from the pages of the expert caches' elastic tails (aliased: both
  // buffers map them) and then from new pages charged to the session budget, and stays mapped. A loan empties the
  // donor tails without unmapping them, so lending and returning cost no VMM calls.
  bool BeginLoan() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!device_vmm_ || loaned_ || failed_) return false;
    idle_cv_.wait(lock, [&] { return !running_.load(std::memory_order_acquire); });
    loaned_ = true;
    return true;
  }
  bool DeviceCapable() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return device_vmm_ != nullptr && !failed_;
  }
  bool DeviceMapped() const noexcept { return device_mapped_; }
  // Maps the device buffer, taking pages from the back of `donors`. Returns the donor handles that are mapped now: a
  // page popped from `donors` can still be dropped (a failed map or an OOM rollback).
  std::vector<CUmemGenericAllocationHandle> MapDevice(std::vector<CUmemGenericAllocationHandle> donors) {
    device_vmm_->GrowToSlotsAliased(device_vmm_->MaxSlots(), donors);
    device_mapped_ = true;
    return device_vmm_->ForeignHandles();
  }
  // Enables the mapped slots for the loan's jobs, or none.
  int EndLoan(bool use_device) {
    std::lock_guard<std::mutex> lock(mutex_);
    device_slots_ = use_device ? device_vmm_->ActiveSlots() : 0;
    return device_slots_;
  }
  // Stops the job and waits until no stream reads the device buffer: direct waves read it on the compute streams and
  // fragmented ones on the copy stream. False when nothing is on loan.
  bool BeginReturn() {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!loaned_) return false;
      cancel_.store(true, std::memory_order_release);
      idle_cv_.wait(lock, [&] { return !running_.load(std::memory_order_acquire); });
      owner_ = nullptr;
      device_job_ = false;
      device_slots_ = 0;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) static_cast<void>(cudaGetLastError());
    return true;
  }
  void EndReturn() {
    std::lock_guard<std::mutex> lock(mutex_);
    loaned_ = false;
  }
  size_t DeviceAliasedBytes() const noexcept { return device_vmm_ ? device_vmm_->AliasedBytes() : 0; }
  size_t DeviceMappedBytes() const noexcept {
    return device_vmm_ ? device_vmm_->MappedBytes() + device_vmm_->AliasedBytes() : 0;
  }
  int DeviceMaxSlots() const noexcept { return device_vmm_ ? device_vmm_->MaxSlots() : 0; }
  bool Loaned() const noexcept { return loaned_; }
  // Once the owner has routed its tokens, the worker skips the experts it has not copied yet that the call does not
  // use. `routed` tells whether an expert is used; experts are posted most likely first, so the skipped ones are mostly
  // at the end of the job.
  template <typename Routed>
  void SkipUnrouted(const Routed& routed) {
    needed_.assign(static_cast<size_t>(job_slots_), 0);
    for (size_t e = 0; e < slot_of_.size(); ++e) {
      if (slot_of_[e] >= 0 && routed(static_cast<int>(e))) needed_[static_cast<size_t>(slot_of_[e])] = 1;
    }
    needed_set_.store(true, std::memory_order_release);
  }
  int JobExperts() const noexcept { return job_slots_; }
  int SkippedExperts() const noexcept { return skipped_.load(std::memory_order_relaxed); }

  // The worker holds between batches while paused: the main thread's routing is on the critical path and shares the
  // DRAM bandwidth the copies saturate. Never wait for the worker while paused.
  void SetPaused(bool paused) noexcept { paused_.store(paused, std::memory_order_release); }

  // Consumer view, on the main thread while `owner` owns the current job. A job filtered by SkipUnrouted serves only the
  // call that filtered it: the slots of the skipped experts count as ready but hold other weights.
  bool IsOwner(const void* owner) const noexcept {
    return owner != nullptr && owner_ == owner && !needed_set_.load(std::memory_order_relaxed);
  }
  int SlotOf(int expert) const noexcept {
    return expert >= 0 && static_cast<size_t>(expert) < slot_of_.size() ? slot_of_[static_cast<size_t>(expert)] : -1;
  }
  // Waits until `slots` slots are staged; false when the job ended (cancelled or failed) first.
  bool WaitReady(int slots, uint64_t* waited_ns) const noexcept {
    if (ready_.load(std::memory_order_acquire) >= slots) return true;
    const auto start = std::chrono::steady_clock::now();
    bool ok = false;
    for (;;) {
      if (ready_.load(std::memory_order_acquire) >= slots) {
        ok = true;
        break;
      }
      if (!running_.load(std::memory_order_acquire)) {
        ok = ready_.load(std::memory_order_acquire) >= slots;
        break;
      }
      std::this_thread::yield();
    }
    if (waited_ns != nullptr) {
      *waited_ns += static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    }
    return ok;
  }
  bool IsDeviceJob() const noexcept { return device_job_; }
  // Whether the next jobs go to the device buffer.
  bool DeviceEnabled() const noexcept { return device_slots_ > 0; }

  Status WaitForDeviceBatch(int slot, cudaStream_t stream) const {
    CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, device_ready_[slot / kDeviceBatchExperts], 0));
    return Status::OK();
  }

  uint8_t* DeviceSlice(int first, std::array<size_t, kBanks>& offsets) const noexcept {
    for (int b = 0; b < kBanks; ++b) {
      offsets[b] = device_bank_offset_[b] + static_cast<size_t>(first) * bank_bytes_[b];
    }
    return device_base_;
  }

  Status RecordComputeRead(cudaStream_t stream) const {
    CUDA_RETURN_IF_ERROR(cudaEventRecord(last_compute_read_, stream));
    return Status::OK();
  }

  // Fragmented waves and waves that may supply promotions still need the compact landing ring layout.
  Status CopyWave(gsl::span<const int> slots, uint8_t* landing, const std::array<size_t, kBanks>& offsets,
                  cudaStream_t stream) const {
    bool complete = false;
    const auto drain_on_error = gsl::finally([&]() {
      if (!complete) static_cast<void>(cudaStreamSynchronize(stream));
    });
    if (device_job_) {
      const int last_slot = *std::max_element(slots.begin(), slots.end());
      ORT_RETURN_IF_ERROR(WaitForDeviceBatch(last_slot, stream));
    }
    const uint8_t* source = device_job_ ? device_base_ : base_;
    const auto& source_offset = device_job_ ? device_bank_offset_ : bank_offset_;
    const auto kind = device_job_ ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    for (int bank = 0; bank < kBanks; ++bank) {
      const size_t bytes = bank_bytes_[bank];
      for (size_t r0 = 0; r0 < slots.size();) {
        size_t r1 = r0 + 1;
        while (r1 < slots.size() && slots[r1] == slots[r1 - 1] + 1) ++r1;
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            landing + offsets[bank] + r0 * bytes,
            source + source_offset[bank] + static_cast<size_t>(slots[r0]) * bytes,
            (r1 - r0) * bytes, kind, stream));
        r0 = r1;
      }
    }
    CUDA_RETURN_IF_ERROR(cudaEventRecord(last_read_, stream));
    complete = true;
    return Status::OK();
  }

 private:
  void Loop() {
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || pending_; });
        if (stop_) return;
        pending_ = false;
      }
      // The job, its slot count and the bank layout stay unchanged while running_ is set.
      const Job& job = job_;
      auto err = cudaSetDevice(job.device_id);
      if (err == cudaSuccess) err = cudaEventSynchronize(posted_);
      if (err == cudaSuccess && last_compute_read_ != nullptr) err = cudaEventSynchronize(last_compute_read_);
      // The consumer may have skipped some experts. Their old H2D reads must also finish before the host buffer
      // is overwritten, even if the landing ring has already finished reading the device buffer.
      if (err == cudaSuccess && device_stream_ != nullptr) err = cudaStreamSynchronize(device_stream_);
      if (err == cudaSuccess) {
        constexpr size_t kSliceBytes = size_t{128} << 10;
        std::array<size_t, kBanks> slices{};
        size_t tasks_per_expert = 0;
        for (int b = 0; b < kBanks; ++b) {
          slices[b] = std::max<size_t>(1, (job.bank_bytes[b] + kSliceBytes - 1) / kSliceBytes);
          tasks_per_expert += slices[b];
        }
        const int batch_experts = device_job_ ? kDeviceBatchExperts : kBatchExperts;
        for (int s0 = 0; s0 < job_slots_ && !cancel_.load(std::memory_order_acquire); s0 += batch_experts) {
          while (paused_.load(std::memory_order_acquire) && !cancel_.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
          const int s1 = std::min(job_slots_, s0 + batch_experts);
          std::array<int, std::max(kBatchExperts, kDeviceBatchExperts)> batch_slots{};
          int batch_count = 0;
          const bool filter = needed_set_.load(std::memory_order_acquire);
          for (int slot = s0; slot < s1; ++slot) {
            if (!filter || needed_[static_cast<size_t>(slot)]) batch_slots[static_cast<size_t>(batch_count++)] = slot;
          }
          if (batch_count < s1 - s0) skipped_.fetch_add(s1 - s0 - batch_count, std::memory_order_relaxed);
          if (batch_count == 0) {
            ready_.store(s1, std::memory_order_release);
            continue;
          }
          auto copy = [&](ptrdiff_t task) noexcept {
            const int slot = batch_slots[static_cast<size_t>(task) / tasks_per_expert];
            size_t sub = static_cast<size_t>(task) % tasks_per_expert;
            int b = 0;
            while (sub >= slices[b]) sub -= slices[b++];
            const size_t bytes = job.bank_bytes[b];
            const size_t off = sub * kSliceBytes;
            CopyToPinnedStaging(base_ + bank_offset_[b] + static_cast<size_t>(slot) * bytes + off,
                                job.sources[b] + static_cast<size_t>(job.experts[slot]) * bytes + off,
                                std::min(kSliceBytes, bytes - off));
          };
          const ptrdiff_t tasks = static_cast<ptrdiff_t>(static_cast<size_t>(batch_count) * tasks_per_expert);
          if (job.pool_threads > 0) {
            SharedSpinPool(job.pool_threads).ParallelFor(tasks, copy, 1);
          } else {
            for (ptrdiff_t t = 0; t < tasks; ++t) copy(t);
          }
          if (device_job_) {
            for (int b = 0; b < kBanks && err == cudaSuccess; ++b) {
              const size_t bytes = job.bank_bytes[b];
              for (int r0 = 0; r0 < batch_count && err == cudaSuccess;) {
                int r1 = r0 + 1;
                while (r1 < batch_count && batch_slots[r1] == batch_slots[r1 - 1] + 1) ++r1;
                const size_t rows = static_cast<size_t>(batch_slots[r0]) * bytes;
                err = cudaMemcpyAsync(device_base_ + device_bank_offset_[b] + rows, base_ + bank_offset_[b] + rows,
                                      static_cast<size_t>(r1 - r0) * bytes, cudaMemcpyHostToDevice, device_stream_);
                r0 = r1;
              }
            }
            if (err == cudaSuccess) err = cudaEventRecord(device_ready_[s0 / kDeviceBatchExperts], device_stream_);
#if defined(_WIN32)
            // Submit the batch now rather than leaving WDDM to flush it when the consumer waits on the event.
            if (err == cudaSuccess) {
              const auto query = cudaStreamQuery(device_stream_);
              if (query != cudaSuccess && query != cudaErrorNotReady) err = query;
            }
#endif
            if (err != cudaSuccess) break;
          }
          ready_.store(s1, std::memory_order_release);
        }
      }
      if (err != cudaSuccess) {
        std::fprintf(stderr, "QMoEOffload stream lookahead worker failed: %s\n", cudaGetErrorString(err));
        static_cast<void>(cudaGetLastError());
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (err != cudaSuccess) failed_ = true;
        running_.store(false, std::memory_order_release);
      }
      idle_cv_.notify_all();
    }
  }

  static constexpr int kBatchExperts = 8;
  static constexpr int kDeviceBatchExperts = 16;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  std::thread worker_;
  bool stop_ = false;
  bool pending_ = false;
  bool failed_ = false;
  std::atomic<bool> paused_{false};
  std::atomic<bool> running_{false};
  std::atomic<bool> cancel_{false};
  std::atomic<int> ready_{0};
  std::vector<uint8_t> needed_;  // by slot; the worker reads it once needed_set_
  std::atomic<bool> needed_set_{false};
  std::atomic<int> skipped_{0};
  Job job_;
  int job_slots_ = 0;
  const void* owner_ = nullptr;
  std::vector<int> slot_of_;
  std::array<size_t, kBanks> bank_offset_{};
  std::array<size_t, kBanks> bank_bytes_{};
  uint8_t* base_ = nullptr;
  // Device lookahead: a VMM address range mapped at the first prefill (MapDevice), used only while on loan.
  std::unique_ptr<onnxruntime::cuda::CudaVmmMultiBankBuffer> device_vmm_;
  uint8_t* device_base_ = nullptr;
  std::array<size_t, kBanks> device_bank_bytes_{};
  std::array<size_t, kBanks> device_bank_offset_{};
  int device_slots_ = 0;  // mapped expert slots
  bool loaned_ = false;
  bool device_mapped_ = false;
  cudaStream_t device_stream_ = nullptr;
  std::vector<cudaEvent_t> device_ready_;
  bool device_job_ = false;
  size_t buffer_bytes_ = 0;
  std::shared_ptr<CudaDeviceMemoryBudget> session_budget_;  // holds the session charge; released with base_
  int device_id_ = -1;
  cudaEvent_t posted_ = nullptr;     // the worker writes after it
  cudaEvent_t last_read_ = nullptr;  // the destructor frees after it
  cudaEvent_t last_compute_read_ = nullptr;
};

struct QMoEOffload::CpuWork {
  struct ExpertCall {
    int expert;
    size_t first;
    int count;
  };
  struct alignas(64) PaddedAtomicInt {
    std::atomic<int> value{0};
  };
  static constexpr size_t kMaxGroupSlots = 64;
  InlinedVector<float> reordered;
  InlinedVector<float> intermediate;
  InlinedVector<float> result;
  InlinedVector<float> natural;
  InlinedVector<float> token_rows;
  InlinedVector<char> token_ready;
  InlinedVector<uint8_t> expert_invocation_rows;
  InlinedVector<InlinedVector<int>> expert_routes;
  InlinedVector<ExpertCall> calls;
  std::unique_ptr<PaddedAtomicInt[]> fc1_done = std::make_unique<PaddedAtomicInt[]>(kMaxGroupSlots);
  std::unique_ptr<PaddedAtomicInt[]> slot_ready = std::make_unique<PaddedAtomicInt[]>(kMaxGroupSlots);
  std::array<uint8_t*, kMaxGroupSlots> slot_load_dst{};
  std::array<const float*, kMaxGroupSlots> slot_act_in{};
  std::array<qmoe_shared::Nvfp4ExpertView, kMaxGroupSlots> slot_view{};

  CpuWork(int /*group_calls*/, int num_experts, int hidden_size, int /*inter_size*/)
      : natural(hidden_size),
        expert_invocation_rows(num_experts, 0),
        expert_routes(num_experts) {}
};

class SessionPromotionBudget {
 public:
  static SessionPromotionBudget& Instance() {
    static SessionPromotionBudget instance;
    return instance;
  }

  // Each session owns its step counters and pinned bounce buffers so interleaved sessions cannot
  // reset each other's step or overwrite DMA sources that are still in flight.
  void Retain(const void* session_key) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++sessions_[session_key].refs;
  }

  // Frees the session's bounce buffers when its last owner is gone. Callers must have drained their streams.
  void Release(const void* session_key) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session_key);
    if (it == sessions_.end()) return;
    if (--it->second.refs <= 0) {
      it->second.FreeBounce();
      sessions_.erase(it);
    }
  }

  void EnsureBounceAllocated(const void* session_key, size_t max_bytes,
                             std::shared_ptr<CudaDeviceMemoryBudget> sess_pinned = nullptr) noexcept {
    if (max_bytes == 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    SessionState& st = sessions_[session_key];
    if (sess_pinned && !st.session_pinned_budget) {
      st.session_pinned_budget = std::move(sess_pinned);
    }
    for (int b = 0; b < 2; ++b) st.EnsureCapacity(b, max_bytes);
  }

  size_t GetAccountedBytes(const void* session_key) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session_key);
    if (it == sessions_.end()) return 0;
    return it->second.pinned_accounted[0] + it->second.pinned_accounted[1];
  }

  bool TryAcquire(const void* session_key, uint64_t step_seq, int max_promotions,
                  size_t max_bytes, size_t promo_bytes,
                  bool need_pinned_bounce = false, uint8_t** out_pinned_bounce = nullptr,
                  std::shared_ptr<CudaDeviceMemoryBudget> sess_pinned = nullptr) noexcept {
    if (out_pinned_bounce) *out_pinned_bounce = nullptr;
    if (max_promotions <= 0 && max_bytes == 0) return true;
    const size_t aligned_promo_bytes = (promo_bytes + 4095u) & ~size_t{4095u};
    std::lock_guard<std::mutex> lock(mutex_);
    SessionState& st = sessions_[session_key];
    if (sess_pinned && !st.session_pinned_budget) {
      st.session_pinned_budget = std::move(sess_pinned);
    }
    if (!st.has_step || step_seq != st.current_step) {
      st.has_step = true;
      st.current_step = step_seq;
      st.promotions_in_step = 0;
      st.bytes_in_step = 0;
      st.step_epoch ^= 1;
      st.WaitSlotIdle(st.step_epoch);
    }
    if (max_promotions > 0 && st.promotions_in_step >= max_promotions) return false;
    if (max_bytes > 0 && st.promotions_in_step > 0 && st.bytes_in_step + aligned_promo_bytes > max_bytes) return false;
    if (need_pinned_bounce && out_pinned_bounce) {
      const int e = st.step_epoch;
      const size_t needed_bytes = st.bytes_in_step + aligned_promo_bytes;
      const size_t batch_bytes =
          static_cast<size_t>(std::max(1, max_promotions)) * aligned_promo_bytes;
      const size_t target_cap =
          max_bytes > 0 ? std::min(max_bytes, std::max(needed_bytes, batch_bytes))
                        : std::max(needed_bytes, batch_bytes);
      st.EnsureCapacity(e, target_cap);
      if ((st.pinned_bounce[e] == nullptr || needed_bytes > st.pinned_cap[e]) &&
          target_cap > needed_bytes) {
        st.EnsureCapacity(e, needed_bytes);
      }
      if (st.pinned_bounce[e] != nullptr && needed_bytes <= st.pinned_cap[e]) {
        *out_pinned_bounce = st.pinned_bounce[e] + st.bytes_in_step;
      }
    }
    ++st.promotions_in_step;
    st.bytes_in_step += aligned_promo_bytes;
    return true;
  }

  void ReleaseIdleBounce(const void* session_key) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session_key);
    if (it == sessions_.end()) return;
    it->second.FreeBounce();
  }

  size_t HeldBytes(const void* session_key) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session_key);
    if (it == sessions_.end()) return 0;
    return it->second.pinned_accounted[0] + it->second.pinned_accounted[1];
  }

  void RecordBounceCopy(const void* session_key, cudaStream_t stream) noexcept {
    if (stream == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session_key);
    if (it == sessions_.end()) return;
    SessionState& st = it->second;
    st.RecordSlotEvent(st.step_epoch, stream);
  }

 private:
  struct SessionState {
    int refs = 0;
    bool has_step = false;
    uint64_t current_step = 0;
    int promotions_in_step = 0;
    size_t bytes_in_step = 0;
    int step_epoch = 0;
    uint8_t* pinned_bounce[2]{nullptr, nullptr};
    size_t pinned_cap[2]{0, 0};
    size_t pinned_accounted[2]{0, 0};
    std::vector<cudaEvent_t> slot_events[2];
    size_t active_events[2]{0, 0};
    std::shared_ptr<CudaDeviceMemoryBudget> session_pinned_budget;

    void RecordSlotEvent(int b, cudaStream_t stream) noexcept {
      if (b < 0 || b > 1 || stream == nullptr) return;
      cudaEvent_t ev = nullptr;
      if (active_events[b] < slot_events[b].size()) {
        ev = slot_events[b][active_events[b]];
      } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess && ev != nullptr) {
        slot_events[b].push_back(ev);
      } else {
        static_cast<void>(cudaGetLastError());
        DrainOrQuarantine(b, stream);
        return;
      }
      if (cudaEventRecord(ev, stream) == cudaSuccess) {
        ++active_events[b];
      } else {
        static_cast<void>(cudaGetLastError());
        DrainOrQuarantine(b, stream);
      }
    }

    // A bounce buffer is reused or freed only after every queued copy reading it is confirmed complete. When a wait
    // fails, completion is unknown, so the buffer is quarantined: dropped from the slot without being freed, so
    // nothing can hand it out again.
    void WaitSlotIdle(int b) noexcept {
      if (b < 0 || b > 1) return;
      for (size_t i = 0; i < active_events[b]; ++i) {
        if (slot_events[b][i] != nullptr && cudaEventSynchronize(slot_events[b][i]) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          DetachSlot(b, /*free_memory=*/false);
          break;
        }
      }
      active_events[b] = 0;
    }

    // Fallback fence when no event can be recorded: draining the stream is the only way left to confirm the copies.
    void DrainOrQuarantine(int b, cudaStream_t stream) noexcept {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        DetachSlot(b, /*free_memory=*/false);
      }
    }

    // Drops the slot's buffer. A buffer that is not freed is leaked on purpose and its budget charge is kept as
    // quarantined, exactly as after a failed driver free.
    void DetachSlot(int b, bool free_memory) noexcept {
      if (pinned_bounce[b] != nullptr) {
        auto host_ledger = GetCudaHostPinnedMemoryBudget();
        const size_t acct = pinned_accounted[b];
        if (acct > 0) {
          if (session_pinned_budget) session_pinned_budget->BeginFree(acct);
          if (host_ledger) host_ledger->BeginFreeAllocated(acct);
        }
        bool ok = false;
        if (free_memory) {
          ok = (cudaFreeHost(pinned_bounce[b]) == cudaSuccess);
          if (!ok) static_cast<void>(cudaGetLastError());
        }
        if (acct > 0) {
          if (session_pinned_budget) session_pinned_budget->FinishFree(acct, ok);
          if (host_ledger) host_ledger->FinishFreeAllocated(acct, ok);
        }
      }
      pinned_bounce[b] = nullptr;
      pinned_cap[b] = 0;
      pinned_accounted[b] = 0;
    }

    void ReleaseSlot(int b) noexcept {
      WaitSlotIdle(b);
      DetachSlot(b, /*free_memory=*/true);
    }

    void EnsureCapacity(int b, size_t bytes) noexcept {
      size_t eff_bytes = bytes;
      if (session_pinned_budget) {
        const auto stats = session_pinned_budget->GetStats();
        const size_t pinned_limit = stats.limit;
        if (pinned_limit > 0 && pinned_limit < std::numeric_limits<size_t>::max() / 2) {
          eff_bytes = std::min(eff_bytes, std::max<size_t>(size_t{4} << 20, pinned_limit / 8));
          const size_t used_other =
              (stats.committed + stats.pending > pinned_accounted[b])
                  ? (stats.committed + stats.pending - pinned_accounted[b])
                  : 0;
          const size_t rem = (pinned_limit > used_other) ? (pinned_limit - used_other) : 0;
          const size_t other_slot_need = (pinned_accounted[1 - b] == 0) ? (rem / 2) : 0;
          const size_t avail_for_slot = (rem > other_slot_need) ? (rem - other_slot_need) : 0;
          eff_bytes = std::min(eff_bytes, avail_for_slot);
        }
      }
      if (eff_bytes == 0) return;
      if (pinned_bounce[b] != nullptr && pinned_cap[b] >= eff_bytes) return;
      ReleaseSlot(b);
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      CudaDeviceMemoryBudget::Reservation sess_res;
      CudaDeviceMemoryBudget::Reservation host_res;
      try {
        if (session_pinned_budget) sess_res = session_pinned_budget->Reserve(eff_bytes);
        if (host_ledger) host_res = host_ledger->ReserveAllocated(eff_bytes);
      } catch (...) {
        return;
      }
      void* p = nullptr;
      if (cudaHostAlloc(&p, eff_bytes, cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
        if (sess_res.Active()) sess_res.Commit();
        if (host_res.Active()) host_res.Commit();
        pinned_bounce[b] = static_cast<uint8_t*>(p);
        pinned_cap[b] = eff_bytes;
        pinned_accounted[b] = eff_bytes;
      } else {
        static_cast<void>(cudaGetLastError());
      }
    }

    void FreeBounce() noexcept {
      for (int b = 0; b < 2; ++b) {
        ReleaseSlot(b);
        for (cudaEvent_t ev : slot_events[b]) {
          if (ev != nullptr) {
            static_cast<void>(cudaEventDestroy(ev));
          }
        }
        slot_events[b].clear();
        active_events[b] = 0;
      }
      session_pinned_budget.reset();
    }
  };

  ~SessionPromotionBudget() {
    for (auto& kv : sessions_) kv.second.FreeBounce();
  }

  std::mutex mutex_;
  std::map<const void*, SessionState> sessions_;
};

struct QMoEOffload::SharedLayerCache {
  int device_id = -1;
  int64_t layer_index = -1;
  int num_experts = 0;
  int hidden_size = 0;
  int inter_size = 0;
  int resident_slots = 0;
  int physical_slots = 0;
  std::array<size_t, 6> bank_bytes{};
  std::array<size_t, 6> bank_offsets{};
  uint8_t* slab_ptr = nullptr;
  const int* slot_table_dev_ptr = nullptr;
  const InlinedVector<int>* expert_slot_ptr = nullptr;
  const InlinedVector<int32_t>* host_slot_ptr = nullptr;
  const QMoEOffload* owner = nullptr;
  const void* session_scope = nullptr;
  const uint8_t* fc1_w_id = nullptr;
  QMoEHostBankSignature host_sig{};
  qmoe_shared::FileExpertStore* file_store_ptr = nullptr;
  qmoe_shared::Nvfp4ExpertBlockLayout nvfp4_layout{};
  bool host_cache_mapped = false;

  static std::mutex& Mutex() {
    static std::mutex m;
    return m;
  }
  static std::map<std::pair<int, int64_t>, std::weak_ptr<SharedLayerCache>>& Registry() {
    static std::map<std::pair<int, int64_t>, std::weak_ptr<SharedLayerCache>> reg;
    return reg;
  }
  static std::map<std::pair<int, int64_t>, std::vector<std::weak_ptr<SharedLayerCache>>>& MultiRegistry() {
    static std::map<std::pair<int, int64_t>, std::vector<std::weak_ptr<SharedLayerCache>>> reg;
    return reg;
  }
  static void RegisterForLayer(int64_t target_layer, const std::shared_ptr<SharedLayerCache>& entry) {
    if (!entry) return;
    std::lock_guard<std::mutex> lock(Mutex());
    Registry()[{entry->device_id, target_layer}] = entry;
    auto& vec = MultiRegistry()[{entry->device_id, target_layer}];
    vec.erase(std::remove_if(vec.begin(), vec.end(),
                             [&entry](const std::weak_ptr<SharedLayerCache>& w) {
                               auto sp = w.lock();
                               return !sp || sp->owner == nullptr || sp->owner == entry->owner;
                             }),
              vec.end());
    vec.push_back(entry);
  }
  static void Register(const std::shared_ptr<SharedLayerCache>& entry) {
    if (!entry) return;
    RegisterForLayer(entry->layer_index, entry);
  }
  static bool SignatureCompatible(const SharedLayerCache& sp,
                                  const QMoEHostBankSignature* req_sig,
                                  bool require_full_signature) noexcept {
    if (!req_sig) return !require_full_signature;
    if (require_full_signature) {
      return sp.host_sig.MatchesAllPresent(*req_sig);
    }
    if (req_sig->fc1_w && sp.host_sig.fc1_w && req_sig->fc1_w != sp.host_sig.fc1_w) return false;
    if (req_sig->fc2_w && sp.host_sig.fc2_w && req_sig->fc2_w != sp.host_sig.fc2_w) return false;
    if (req_sig->fc1_s && sp.host_sig.fc1_s && req_sig->fc1_s != sp.host_sig.fc1_s) return false;
    if (req_sig->fc2_s && sp.host_sig.fc2_s && req_sig->fc2_s != sp.host_sig.fc2_s) return false;
    if (req_sig->fc1_g && sp.host_sig.fc1_g && req_sig->fc1_g != sp.host_sig.fc1_g) return false;
    if (req_sig->fc2_g && sp.host_sig.fc2_g && req_sig->fc2_g != sp.host_sig.fc2_g) return false;
    return true;
  }
  static std::shared_ptr<SharedLayerCache> FindMatching(int dev_id, int64_t l_idx,
                                                        int num_e, int hid, int inter,
                                                        const uint8_t* fc1_w = nullptr,
                                                        const void* scope = nullptr,
                                                        const QMoEHostBankSignature* req_sig = nullptr,
                                                        const std::array<size_t, 6>* req_bank_bytes = nullptr) {
    std::lock_guard<std::mutex> lock(Mutex());
    auto& mreg = MultiRegistry();
    auto mit = mreg.find({dev_id, l_idx});
    if (mit != mreg.end()) {
      for (auto it = mit->second.rbegin(); it != mit->second.rend(); ++it) {
        auto sp = it->lock();
        if (!sp || sp->owner == nullptr) continue;
        if (sp->num_experts != num_e || sp->hidden_size != hid || sp->inter_size != inter) continue;
        if (fc1_w != nullptr && sp->fc1_w_id != nullptr && sp->fc1_w_id != fc1_w) continue;
        if (scope != nullptr && sp->session_scope != nullptr && sp->session_scope != scope) continue;
        if (req_bank_bytes != nullptr && sp->bank_bytes != *req_bank_bytes) continue;
        if (!SignatureCompatible(*sp, req_sig, /*require_full_signature=*/false)) continue;
        return sp;
      }
    }
    auto& reg = Registry();
    auto it = reg.find({dev_id, l_idx});
    if (it != reg.end()) {
      auto sp = it->second.lock();
      if (sp && sp->owner != nullptr &&
          sp->num_experts == num_e && sp->hidden_size == hid && sp->inter_size == inter &&
          (fc1_w == nullptr || sp->fc1_w_id == nullptr || sp->fc1_w_id == fc1_w) &&
          (scope == nullptr || sp->session_scope == nullptr || sp->session_scope == scope) &&
          (req_bank_bytes == nullptr || sp->bank_bytes == *req_bank_bytes) &&
          SignatureCompatible(*sp, req_sig, /*require_full_signature=*/false)) {
        return sp;
      }
    }
    // Cross-layer lookup requires EVERY expert bank pointer and layout size to match, not just FC1 weights.
    if (scope != nullptr && req_sig != nullptr && (req_sig->fc1_w != nullptr || req_sig->expert_blocks != nullptr)) {
      for (auto& [key, vec] : mreg) {
        if (key.first != dev_id) continue;
        for (auto vit = vec.rbegin(); vit != vec.rend(); ++vit) {
          auto sp = vit->lock();
          if (sp && sp->owner != nullptr && sp->session_scope == scope &&
              sp->num_experts == num_e && sp->hidden_size == hid && sp->inter_size == inter &&
              (req_bank_bytes == nullptr || sp->bank_bytes == *req_bank_bytes) &&
              SignatureCompatible(*sp, req_sig, /*require_full_signature=*/true)) {
            return sp;
          }
        }
      }
    }
    return nullptr;
  }
};

namespace {

std::atomic<bool> g_prefill_dma_active{false};
std::atomic<int64_t> g_step_prefill_remaining_tokens{0};

struct DenseLayerHostWeights {
  int num_experts = 0;
  int hidden_size = 0;
  int inter_size = 0;
  const uint8_t* fc1_w = nullptr;
  const uint8_t* fc1_s = nullptr;
  const float* fc1_g = nullptr;
  const uint8_t* fc2_w = nullptr;
  const uint8_t* fc2_s = nullptr;
  const float* fc2_g = nullptr;
};

struct DevicePrefillDmaState {
  std::mutex mutex;
  std::mutex lease_mutex;
  cudaEvent_t lease_done_event = nullptr;
  bool lease_done_recorded = false;
  std::map<int64_t, DenseLayerHostWeights> dense_layers;
  cudaStream_t dma_stream = nullptr;
  cudaEvent_t dma_done_event[2]{nullptr, nullptr};
  cudaEvent_t compute_done_event[2]{nullptr, nullptr};
  bool dma_done_recorded[2]{false, false};
  bool compute_done_recorded[2]{false, false};
  int64_t buffered_layer[2]{-1, -1};
  int buffered_pass[2]{-1, -1};
  int buffered_cold_count[2]{0, 0};
  bool buffered_compact_pack[2]{false, false};
  int64_t current_tile_rows = 0;

  uint8_t* host_staging[2]{nullptr, nullptr};
  size_t host_staging_bytes = 0;
  size_t host_staging_accounted_bytes = 0;
  std::shared_ptr<CudaDeviceMemoryBudget> host_staging_session_budget;
  int* host_active_mask = nullptr;
  int host_active_mask_cap = 0;
  size_t host_active_mask_accounted_bytes = 0;
  std::shared_ptr<CudaDeviceMemoryBudget> host_active_mask_session_budget;
  int64_t active_mask_layer = -1;
  uint8_t* workspace_dev = nullptr;
  size_t workspace_bytes = 0;
  int workspace_runner_experts = 0;
  int workspace_num_experts = 0;
  int workspace_hidden = 0;
  int workspace_inter = 0;
  size_t dequant_fc1_offset = 0;
  size_t dequant_fc2_offset = 0;
  size_t staging_fc1_w_offset[2]{0, 0};
  size_t staging_fc2_w_offset[2]{0, 0};
  size_t staging_fc1_s_offset[2]{0, 0};
  size_t staging_fc2_s_offset[2]{0, 0};
  size_t staging_fc1_g_offset[2]{0, 0};
  size_t staging_fc2_g_offset[2]{0, 0};
  size_t hist_offset = 0;
  int max_hist_layers = 64;

  bool prefill_active = false;
  int64_t total_prefill_tokens_accum = 0;
  int last_new_turn_prompt_tokens = 0;
  size_t total_lent_bytes = 0;
  std::vector<int64_t> lent_layers;
  const void* active_session_scope = nullptr;
  int* hist_dev = nullptr;
  size_t hist_bytes_cap = 0;
  int hist_expert_stride = 0;
  int hist_layer_cap = 0;
  bool use_uva_in_dma_pass = false;
  uint64_t mmap_touched_layer_mask = 0;

  void FreeHostStagingLocked() noexcept {
    bool all_ok = true;
    for (int b = 0; b < 2; ++b) {
      if (host_staging[b]) {
        if (cudaFreeHost(host_staging[b]) != cudaSuccess) all_ok = false;
        host_staging[b] = nullptr;
      }
      dma_done_recorded[b] = false;
    }
    if (host_staging_accounted_bytes > 0) {
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      if (host_staging_session_budget) host_staging_session_budget->BeginFree(host_staging_accounted_bytes);
      if (host_ledger) host_ledger->BeginFreeAllocated(host_staging_accounted_bytes);
      if (host_ledger) host_ledger->FinishFreeAllocated(host_staging_accounted_bytes, all_ok);
      if (host_staging_session_budget) host_staging_session_budget->FinishFree(host_staging_accounted_bytes, all_ok);
      host_staging_accounted_bytes = 0;
    }
    host_staging_session_budget.reset();
    host_staging_bytes = 0;
  }

  void FreeHostActiveMaskLocked() noexcept {
    bool ok = true;
    if (host_active_mask) {
      ok = (cudaFreeHost(host_active_mask) == cudaSuccess);
      host_active_mask = nullptr;
      host_active_mask_cap = 0;
    }
    if (host_active_mask_accounted_bytes > 0) {
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      if (host_active_mask_session_budget) host_active_mask_session_budget->BeginFree(host_active_mask_accounted_bytes);
      if (host_ledger) host_ledger->BeginFreeAllocated(host_active_mask_accounted_bytes);
      if (host_ledger) host_ledger->FinishFreeAllocated(host_active_mask_accounted_bytes, ok);
      if (host_active_mask_session_budget) {
        host_active_mask_session_budget->FinishFree(host_active_mask_accounted_bytes, ok);
      }
      host_active_mask_accounted_bytes = 0;
    }
    host_active_mask_session_budget.reset();
    active_mask_layer = -1;
  }

  void FreeHistDevLocked(int device_id) noexcept {
    if (hist_dev) {
      auto dev_budget = GetCudaDeviceMemoryBudgetByOrdinal(device_id);
      if (dev_budget && hist_bytes_cap > 0) dev_budget->BeginFree(hist_bytes_cap);
      const bool ok = (cudaFree(hist_dev) == cudaSuccess);
      if (dev_budget && hist_bytes_cap > 0) dev_budget->FinishFree(hist_bytes_cap, ok);
      hist_dev = nullptr;
    }
    hist_bytes_cap = 0;
    hist_expert_stride = 0;
    hist_layer_cap = 0;
  }

  static DevicePrefillDmaState& ForDevice(int device_id) {
    static std::mutex map_mutex;
    static std::map<int, std::unique_ptr<DevicePrefillDmaState>> states;
    std::lock_guard<std::mutex> lock(map_mutex);
    auto& ptr = states[device_id];
    if (!ptr) ptr = std::make_unique<DevicePrefillDmaState>();
    return *ptr;
  }
};

bool EnqueuePrefillPassDmaLocked(
    DevicePrefillDmaState& state,
    int device_id,
    int64_t target_layer,
    int target_pass,
    int runner_num_experts,
    int buf_idx) {
  if (state.buffered_layer[buf_idx] == target_layer && state.buffered_pass[buf_idx] == target_pass) {
    return true;
  }
  auto it = state.dense_layers.find(target_layer);
  if (it == state.dense_layers.end()) return false;
  const DenseLayerHostWeights& wl = it->second;
  if (!wl.fc1_w || !wl.fc1_s || !wl.fc1_g || !wl.fc2_w || !wl.fc2_s || !wl.fc2_g) return false;
  // The staging offsets and pinned buffers are laid out for the geometry of the last prepared layer. A layer with a
  // different expert count or dimensions (for example a cross-layer prefetch) must wait for its own prepare call,
  // which resizes the buffers, instead of writing past the current layout.
  if (wl.num_experts != state.workspace_num_experts || wl.hidden_size != state.workspace_hidden ||
      wl.inter_size != state.workspace_inter || runner_num_experts != state.workspace_runner_experts) {
    return false;
  }
  const int pass_start = target_pass * runner_num_experts;
  if (pass_start >= wl.num_experts) return false;
  const int count = std::min(runner_num_experts, wl.num_experts - pass_start);

  QMoEHostBankSignature wl_sig{};
  wl_sig.fc1_w = wl.fc1_w;
  wl_sig.fc2_w = wl.fc2_w;
  wl_sig.fc1_s = wl.fc1_s;
  wl_sig.fc2_s = wl.fc2_s;
  wl_sig.fc1_g = wl.fc1_g;
  wl_sig.fc2_g = wl.fc2_g;
  std::shared_ptr<QMoEOffload::SharedLayerCache> locked =
      QMoEOffload::SharedLayerCache::FindMatching(
          device_id, target_layer, wl.num_experts, wl.hidden_size, wl.inter_size,
          wl.fc1_w, state.active_session_scope, &wl_sig);
  const InlinedVector<int>* expert_slot_ptr = nullptr;
  const InlinedVector<int32_t>* host_slot_ptr = nullptr;
  qmoe_shared::FileExpertStore* file_store_ptr = nullptr;
  qmoe_shared::Nvfp4ExpertBlockLayout nvfp4_layout{};
  bool host_cache_uva_mapped = false;
  if (locked) {
    if (locked->owner) {
      locked->owner->SyncPrefillSlotTables(state.dma_stream);
    }
    host_cache_uva_mapped = locked->host_cache_mapped;
    if (locked->slab_ptr != nullptr && locked->expert_slot_ptr != nullptr && locked->resident_slots > 0) {
      expert_slot_ptr = locked->expert_slot_ptr;
    }
    if (locked->file_store_ptr != nullptr) {
      file_store_ptr = locked->file_store_ptr;
      nvfp4_layout = locked->nvfp4_layout;
      host_slot_ptr = locked->host_slot_ptr;
    }
  }

  if (state.compute_done_recorded[buf_idx]) {
    if (cudaStreamWaitEvent(state.dma_stream, state.compute_done_event[buf_idx], 0) != cudaSuccess) return false;
  }

  const size_t fc1_n = static_cast<size_t>(wl.inter_size) * 2;
  const size_t fc1_k = static_cast<size_t>(wl.hidden_size);
  const size_t fc2_n = static_cast<size_t>(wl.hidden_size);
  const size_t fc2_k = static_cast<size_t>(wl.inter_size);
  const size_t fc1_w_stride = fc1_n * (fc1_k / 2);
  const size_t fc2_w_stride = fc2_n * (fc2_k / 2);
  const size_t fc1_s_stride = fc1_n * (fc1_k / 16);
  const size_t fc2_s_stride = fc2_n * (fc2_k / 16);

  uint8_t* dst_fc1_w = state.workspace_dev + state.staging_fc1_w_offset[buf_idx];
  uint8_t* dst_fc2_w = state.workspace_dev + state.staging_fc2_w_offset[buf_idx];
  uint8_t* dst_fc1_s = state.workspace_dev + state.staging_fc1_s_offset[buf_idx];
  uint8_t* dst_fc2_s = state.workspace_dev + state.staging_fc2_s_offset[buf_idx];
  uint8_t* dst_fc1_g = state.workspace_dev + state.staging_fc1_g_offset[buf_idx];
  uint8_t* dst_fc2_g = state.workspace_dev + state.staging_fc2_g_offset[buf_idx];

  const uint8_t* src_fc1_s = wl.fc1_s + static_cast<size_t>(pass_start) * fc1_s_stride;
  const uint8_t* src_fc2_s = wl.fc2_s + static_cast<size_t>(pass_start) * fc2_s_stride;
  const uint8_t* src_fc1_w_base = wl.fc1_w + static_cast<size_t>(pass_start) * fc1_w_stride;
  const uint8_t* src_fc2_w_base = wl.fc2_w + static_cast<size_t>(pass_start) * fc2_w_stride;

  if (state.host_staging[buf_idx] != nullptr) {
    const uint8_t* cache_base = (file_store_ptr != nullptr) ? file_store_ptr->CacheBase() : nullptr;
    const bool has_active_mask =
        (state.active_mask_layer == target_layer && state.host_active_mask != nullptr &&
         wl.num_experts <= state.host_active_mask_cap);
    if (state.dma_done_recorded[buf_idx]) {
      static_cast<void>(cudaEventSynchronize(state.dma_done_event[buf_idx]));
    }
    const size_t map_bytes = (static_cast<size_t>(runner_num_experts) * sizeof(int32_t) + 255) & ~size_t{255};
    const size_t g_bytes = (static_cast<size_t>(wl.num_experts) * sizeof(float) + 255) & ~size_t{255};
    const size_t hdr_bytes = map_bytes + 2 * g_bytes;

    uint8_t* hbuf = state.host_staging[buf_idx];
    auto* h_cold_map = reinterpret_cast<int32_t*>(hbuf);
    for (int i = 0; i < runner_num_experts; ++i) {
      h_cold_map[i] = -1;
    }
    InlinedVector<int> uncached_idx;
    for (int i = 0; i < count; ++i) {
      const int src_e = pass_start + i;
      if (has_active_mask && state.host_active_mask[src_e] < 0) {
        h_cold_map[i] = -1;
      } else if (expert_slot_ptr != nullptr && (*expert_slot_ptr)[src_e] >= 0) {
        h_cold_map[i] = -1;
      } else if (state.use_uva_in_dma_pass && host_cache_uva_mapped &&
                 host_slot_ptr != nullptr && (*host_slot_ptr)[src_e] >= 0) {
        h_cold_map[i] = -2 - (*host_slot_ptr)[src_e];
      } else {
        h_cold_map[i] = static_cast<int32_t>(uncached_idx.size());
        uncached_idx.push_back(i);
      }
    }
    std::memcpy(hbuf + map_bytes, wl.fc1_g, static_cast<size_t>(wl.num_experts) * sizeof(float));
    std::memcpy(hbuf + map_bytes + g_bytes, wl.fc2_g, static_cast<size_t>(wl.num_experts) * sizeof(float));

    const size_t M = uncached_idx.size();
    uint8_t* h_fc1_s = hbuf + hdr_bytes;
    uint8_t* h_fc2_s = h_fc1_s + M * fc1_s_stride;
    uint8_t* h_fc1_w = h_fc2_s + M * fc2_s_stride;
    uint8_t* h_fc2_w = h_fc1_w + M * fc1_w_stride;
    if (M > 0) {
      std::atomic<bool> touched_mmap{false};
      auto copy_expert_fn = [&](ptrdiff_t k_idx) noexcept {
        const size_t dst_k = static_cast<size_t>(k_idx);
        const size_t i = static_cast<size_t>(uncached_idx[dst_k]);
        const size_t src_e = static_cast<size_t>(pass_start) + i;
        if (cache_base != nullptr && host_slot_ptr != nullptr) {
          const int h_slot = (*host_slot_ptr)[src_e];
          if (h_slot >= 0) {
            const uint8_t* slot_data = cache_base + static_cast<size_t>(h_slot) * nvfp4_layout.stride;
            std::memcpy(h_fc1_s + dst_k * fc1_s_stride, slot_data + nvfp4_layout.fc1_scales, fc1_s_stride);
            std::memcpy(h_fc2_s + dst_k * fc2_s_stride, slot_data + nvfp4_layout.fc2_scales, fc2_s_stride);
            std::memcpy(h_fc1_w + dst_k * fc1_w_stride, slot_data + nvfp4_layout.fc1_weights, fc1_w_stride);
            std::memcpy(h_fc2_w + dst_k * fc2_w_stride, slot_data + nvfp4_layout.fc2_weights, fc2_w_stride);
            return;
          }
        }
        touched_mmap.store(true, std::memory_order_relaxed);
        std::memcpy(h_fc1_s + dst_k * fc1_s_stride, wl.fc1_s + src_e * fc1_s_stride, fc1_s_stride);
        std::memcpy(h_fc2_s + dst_k * fc2_s_stride, wl.fc2_s + src_e * fc2_s_stride, fc2_s_stride);
        std::memcpy(h_fc1_w + dst_k * fc1_w_stride, wl.fc1_w + src_e * fc1_w_stride, fc1_w_stride);
        std::memcpy(h_fc2_w + dst_k * fc2_w_stride, wl.fc2_w + src_e * fc2_w_stride, fc2_w_stride);
      };
      static const int pool_threads = []() {
        const int default_pool_threads =
            std::clamp(qmoe::DiscoverPhysicalCoreCount(), 1, 64);
        return std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_THREADS", default_pool_threads), 1, 256);
      }();
      SharedSpinPool(pool_threads).ParallelFor(static_cast<ptrdiff_t>(M), copy_expert_fn, 1);
      if (touched_mmap.load(std::memory_order_relaxed) && target_layer >= 0 && target_layer < 64) {
        state.mmap_touched_layer_mask |= (uint64_t{1} << target_layer);
      }
    }
    const size_t total_dma_bytes =
        hdr_bytes + M * (fc1_s_stride + fc2_s_stride + fc1_w_stride + fc2_w_stride);
    if (cudaMemcpyAsync(dst_fc1_w, hbuf, total_dma_bytes, cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
      return false;
    }
    state.buffered_cold_count[buf_idx] = static_cast<int>(M);
    state.buffered_compact_pack[buf_idx] = true;
  } else {
    state.buffered_cold_count[buf_idx] = count;
    state.buffered_compact_pack[buf_idx] = false;
    if (cudaMemcpyAsync(dst_fc1_g, wl.fc1_g, static_cast<size_t>(wl.num_experts) * sizeof(float),
                        cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
      return false;
    }
    if (cudaMemcpyAsync(dst_fc2_g, wl.fc2_g, static_cast<size_t>(wl.num_experts) * sizeof(float),
                        cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
      return false;
    }
    if (cudaMemcpyAsync(dst_fc1_s, src_fc1_s,
                        static_cast<size_t>(count) * fc1_s_stride, cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
      return false;
    }
    if (cudaMemcpyAsync(dst_fc2_s, src_fc2_s,
                        static_cast<size_t>(count) * fc2_s_stride, cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
      return false;
    }

    if (expert_slot_ptr == nullptr) {
      if (cudaMemcpyAsync(dst_fc1_w, src_fc1_w_base,
                          static_cast<size_t>(count) * fc1_w_stride, cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
        return false;
      }
      if (cudaMemcpyAsync(dst_fc2_w, src_fc2_w_base,
                          static_cast<size_t>(count) * fc2_w_stride, cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
        return false;
      }
    } else {
      // Coalesce cold expert runs; merge across single-expert resident gaps so PCIe DMA bursts stay >= 3-10 MiB.
      int i = 0;
      while (i < count) {
        if ((*expert_slot_ptr)[pass_start + i] >= 0) {
          ++i;
          continue;
        }
        const int r0 = i;
        ++i;
        while (i < count) {
          if ((*expert_slot_ptr)[pass_start + i] < 0) {
            ++i;
          } else if (i + 1 < count && (*expert_slot_ptr)[pass_start + i + 1] < 0) {
            i += 2;  // bridge single resident expert to avoid splitting DMA descriptor
          } else {
            break;
          }
        }
        const int r1 = i;
        const size_t run_len = static_cast<size_t>(r1 - r0);
        if (cudaMemcpyAsync(dst_fc1_w + static_cast<size_t>(r0) * fc1_w_stride,
                            src_fc1_w_base + static_cast<size_t>(r0) * fc1_w_stride,
                            run_len * fc1_w_stride, cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
          return false;
        }
        if (cudaMemcpyAsync(dst_fc2_w + static_cast<size_t>(r0) * fc2_w_stride,
                            src_fc2_w_base + static_cast<size_t>(r0) * fc2_w_stride,
                            run_len * fc2_w_stride, cudaMemcpyHostToDevice, state.dma_stream) != cudaSuccess) {
          return false;
        }
      }
    }
  }

  if (cudaEventRecord(state.dma_done_event[buf_idx], state.dma_stream) != cudaSuccess) {
    return false;
  }
  static_cast<void>(cudaStreamQuery(state.dma_stream));
  state.dma_done_recorded[buf_idx] = true;
  state.buffered_layer[buf_idx] = target_layer;
  state.buffered_pass[buf_idx] = target_pass;
  return true;
}

}  // namespace

bool TryGetQMoEResidentLayerSlabView(
    int device_id,
    int64_t layer_index,
    int num_experts,
    int hidden_size,
    int inter_size,
    QMoEResidentLayerSlabView* out_view,
    cudaStream_t stream,
    const uint8_t* fc1_w_id,
    const void* session_scope,
    const QMoEHostBankSignature* host_sig) {
  if (!out_view || layer_index < 0) return false;
  std::shared_ptr<QMoEOffload::SharedLayerCache> locked =
      QMoEOffload::SharedLayerCache::FindMatching(
          device_id, layer_index, num_experts, hidden_size, inter_size, fc1_w_id, session_scope, host_sig);
  if (!locked || locked->num_experts != num_experts || locked->hidden_size != hidden_size ||
      locked->inter_size != inter_size || !locked->slot_table_dev_ptr ||
      locked->resident_slots <= 0) {
    return false;
  }
  const bool has_gpu_slab = (locked->slab_ptr != nullptr && locked->expert_slot_ptr != nullptr);
  if (has_gpu_slab) {
    out_view->fc1_weights = locked->slab_ptr + locked->bank_offsets[0];
    out_view->fc2_weights = locked->slab_ptr + locked->bank_offsets[1];
    out_view->fc1_scales = locked->slab_ptr + locked->bank_offsets[2];
    out_view->fc2_scales = locked->slab_ptr + locked->bank_offsets[3];
    out_view->slot_table_dev = locked->slot_table_dev_ptr;
  }
  if (locked->owner) {
    locked->host_cache_mapped = locked->owner->host_cache_mapped_;
  }
  bool coverage_computed = false;
  if (locked->owner && locked->owner->host_cache_mapped_ && locked->file_store_ptr != nullptr) {
    locked->owner->SyncPrefillSlotTables(stream);
    if (uint8_t* cache_base = locked->file_store_ptr->CacheBase()) {
      void* mapped_dev_ptr = nullptr;
      const uint8_t* dev_cache_base =
          (cudaHostGetDevicePointer(&mapped_dev_ptr, cache_base, 0) == cudaSuccess && mapped_dev_ptr != nullptr)
              ? static_cast<const uint8_t*>(mapped_dev_ptr)
              : cache_base;
      out_view->host_fc1_weights = dev_cache_base + locked->nvfp4_layout.fc1_weights;
      out_view->host_fc2_weights = dev_cache_base + locked->nvfp4_layout.fc2_weights;
      out_view->host_fc1_scales = dev_cache_base + locked->nvfp4_layout.fc1_scales;
      out_view->host_fc2_scales = dev_cache_base + locked->nvfp4_layout.fc2_scales;
      out_view->host_expert_stride = locked->nvfp4_layout.stride;
      out_view->host_slot_table_dev = locked->slot_table_dev_ptr + num_experts;
      out_view->all_experts_cached = true;
      coverage_computed = true;
      for (int e = 0; e < num_experts; ++e) {
        const bool in_gpu = has_gpu_slab && ((*locked->expert_slot_ptr)[e] >= 0);
        const bool in_host = (locked->host_slot_ptr != nullptr) && ((*locked->host_slot_ptr)[e] >= 0);
        if (!in_gpu && !in_host) {
          out_view->all_experts_cached = false;
          break;
        }
      }
    }
  }
  if (!coverage_computed) {
    // Without a mapped host cache, only the GPU slab can serve an expert without reading the source banks.
    out_view->all_experts_cached = has_gpu_slab;
    for (int e = 0; has_gpu_slab && e < num_experts; ++e) {
      if ((*locked->expert_slot_ptr)[e] < 0) {
        out_view->all_experts_cached = false;
        break;
      }
    }
  }
  return out_view->slot_table_dev != nullptr || out_view->host_slot_table_dev != nullptr;
}

void RegisterQMoEDenseLayerHostWeights(
    int device_id, int64_t layer_index, int num_experts, int hidden_size, int inter_size,
    const uint8_t* fc1_w, const uint8_t* fc1_s, const float* fc1_g,
    const uint8_t* fc2_w, const uint8_t* fc2_s, const float* fc2_g) {
  if (layer_index < 0 || !fc1_w || !fc1_s || !fc1_g || !fc2_w || !fc2_s || !fc2_g) return;
  auto& state = DevicePrefillDmaState::ForDevice(device_id);
  std::lock_guard<std::mutex> lock(state.mutex);
  state.dense_layers[layer_index] = DenseLayerHostWeights{
      num_experts, hidden_size, inter_size, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g};
}

void UnregisterQMoEDenseLayerHostWeights(
    int device_id, int64_t layer_index, const uint8_t* fc1_w) {
  if (device_id < 0 || layer_index < 0) return;
  auto& state = DevicePrefillDmaState::ForDevice(device_id);
  std::lock_guard<std::mutex> lock(state.mutex);
  auto it = state.dense_layers.find(layer_index);
  if (it != state.dense_layers.end() && (fc1_w == nullptr || it->second.fc1_w == fc1_w)) {
    state.dense_layers.erase(it);
    for (int b = 0; b < 2; ++b) {
      if (state.buffered_layer[b] == layer_index) {
        state.buffered_layer[b] = -1;
        state.buffered_pass[b] = -1;
      }
    }
  }
  if (state.dense_layers.empty()) {
    int prev_dev = -1;
    const bool restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id);
    if (restore_dev) static_cast<void>(cudaSetDevice(device_id));
    if (state.dma_stream) {
      static_cast<void>(cudaStreamSynchronize(state.dma_stream));
    }
    state.FreeHostStagingLocked();
    state.FreeHostActiveMaskLocked();
    state.FreeHistDevLocked(device_id);
    if (state.workspace_dev) {
      auto dev_budget = GetCudaDeviceMemoryBudgetByOrdinal(device_id);
      if (dev_budget && state.workspace_bytes > 0) dev_budget->BeginFree(state.workspace_bytes);
      const bool ok = (cudaFree(state.workspace_dev) == cudaSuccess);
      if (dev_budget && state.workspace_bytes > 0) dev_budget->FinishFree(state.workspace_bytes, ok);
      state.workspace_dev = nullptr;
      state.workspace_bytes = 0;
      state.workspace_runner_experts = 0;
      state.workspace_num_experts = 0;
    }
    state.lent_layers.clear();
    state.total_lent_bytes = 0;
    state.prefill_active = false;
    state.total_prefill_tokens_accum = 0;
    state.active_session_scope = nullptr;
    state.mmap_touched_layer_mask = 0;
    if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
  }
}

QMoEPrefillDmaLease::QMoEPrefillDmaLease(int device_id, cudaStream_t exec_stream)
    : device_id_(device_id), exec_stream_(exec_stream) {
  auto& state = DevicePrefillDmaState::ForDevice(device_id_);
  state.lease_mutex.lock();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.lease_done_event == nullptr) {
    if (cudaEventCreateWithFlags(&state.lease_done_event, cudaEventDisableTiming) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      state.lease_done_event = nullptr;
      return;
    }
  }
  if (state.lease_done_recorded) {
    static_cast<void>(cudaStreamWaitEvent(exec_stream_, state.lease_done_event, 0));
    if (state.dma_stream) static_cast<void>(cudaStreamWaitEvent(state.dma_stream, state.lease_done_event, 0));
  }
}

QMoEPrefillDmaLease::~QMoEPrefillDmaLease() {
  auto& state = DevicePrefillDmaState::ForDevice(device_id_);
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.lease_done_event != nullptr &&
        cudaEventRecord(state.lease_done_event, exec_stream_) == cudaSuccess) {
      state.lease_done_recorded = true;
    } else {
      static_cast<void>(cudaGetLastError());
    }
  }
  state.lease_mutex.unlock();
}

bool TryPrepareQMoEPrefillDmaLayer(
    int device_id, int64_t layer_index, int num_experts, int hidden_size, int inter_size,
    int runner_num_experts, int64_t tile_rows, size_t elem_size,
    const uint8_t* fc1_w, const uint8_t* fc1_s, const float* fc1_g,
    const uint8_t* fc2_w, const uint8_t* fc2_s, const float* fc2_g,
    cudaStream_t exec_stream, QMoEPrefillPassDmaView* out_view,
    const void* session_scope, size_t caller_working_bytes) {
  if (!out_view || layer_index < 0 || runner_num_experts <= 0 || runner_num_experts >= num_experts) return false;
  if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_ENABLE_PREFILL_DMA", 1) == 0) return false;

  bool has_offload_cache = false;
  bool bounded_host_cache = false;
  (void)bounded_host_cache;
  bool has_uncached_cold_experts = false;
  const void* req_session_scope = session_scope;
  const QMoEOffload* matched_owner = nullptr;
  QMoEHostBankSignature dma_sig{};
  dma_sig.fc1_w = fc1_w;
  dma_sig.fc2_w = fc2_w;
  dma_sig.fc1_s = fc1_s;
  dma_sig.fc2_s = fc2_s;
  dma_sig.fc1_g = fc1_g;
  dma_sig.fc2_g = fc2_g;
  if (auto matched = QMoEOffload::SharedLayerCache::FindMatching(
          device_id, layer_index, num_experts, hidden_size, inter_size, fc1_w, session_scope, &dma_sig)) {
    if (matched->resident_slots >= 0) {
      has_offload_cache = true;
      req_session_scope = matched->session_scope;
      matched_owner = matched->owner;
      if (matched->owner) {
        if (matched->owner->host_cache_bytes_ > 0) {
          bounded_host_cache = true;
          const bool use_host_uva =
              matched->owner->host_cache_mapped_ &&
              (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_DMA_USE_HOST_UVA", 0) != 0);
          const size_t covered = use_host_uva
                                     ? (matched->owner->file_expert_store_.CacheSlots() +
                                        static_cast<size_t>(matched->owner->base_resident_slots_))
                                     : static_cast<size_t>(matched->owner->base_resident_slots_);
          if (covered < static_cast<size_t>(num_experts)) {
            has_uncached_cold_experts = true;
          }
        } else if (!matched->owner->all_expert_banks_registered_ &&
                   matched->owner->base_resident_slots_ < num_experts) {
          has_uncached_cold_experts = true;
        }
      }
    }
  }
  if (!has_offload_cache) return false;

  const bool consumed_new_turn = ConsumeQMoEPrefillNewTurn(req_session_scope);
  if (consumed_new_turn) {
    g_step_prefill_remaining_tokens.store(0, std::memory_order_release);
    FinalizeQMoEPrefillAndSeedDecode(device_id, exec_stream, req_session_scope);
  }

  auto& state = DevicePrefillDmaState::ForDevice(device_id);
  std::lock_guard<std::mutex> lock(state.mutex);
  state.active_session_scope = req_session_scope;
  const auto prev_dl = state.dense_layers.find(layer_index);
  if (prev_dl == state.dense_layers.end() ||
      prev_dl->second.num_experts != num_experts ||
      prev_dl->second.hidden_size != hidden_size ||
      prev_dl->second.inter_size != inter_size ||
      prev_dl->second.fc1_w != fc1_w ||
      prev_dl->second.fc2_w != fc2_w ||
      prev_dl->second.fc1_s != fc1_s ||
      prev_dl->second.fc2_s != fc2_s ||
      prev_dl->second.fc1_g != fc1_g ||
      prev_dl->second.fc2_g != fc2_g) {
    for (int b = 0; b < 2; ++b) {
      if (state.buffered_layer[b] == layer_index) {
        state.buffered_layer[b] = -1;
        state.buffered_pass[b] = -1;
      }
    }
  }
  state.dense_layers[layer_index] = DenseLayerHostWeights{
      num_experts, hidden_size, inter_size, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g};

  auto lend_tail_slabs_up_to = [&](size_t target_total_bytes) {
    if (state.total_lent_bytes >= target_total_bytes) return;
    std::vector<const QMoEOffload*> owners_to_lend;
    std::vector<int64_t> layers_to_lend;
    {
      std::lock_guard<std::mutex> cache_lock(QMoEOffload::SharedLayerCache::Mutex());
      auto& reg = QMoEOffload::SharedLayerCache::Registry();
      for (auto it = reg.rbegin(); it != reg.rend(); ++it) {
        if (it->first.first != device_id) continue;
        auto locked = it->second.lock();
        if (locked && locked->owner && locked->slab_ptr != nullptr &&
            !locked->owner->int4_bank_mode_ && !locked->owner->int3_bank_mode_ &&
            (req_session_scope == nullptr || locked->session_scope == req_session_scope)) {
          owners_to_lend.push_back(locked->owner);
          layers_to_lend.push_back(it->first.second);
        }
      }
    }
    for (size_t idx = 0; idx < owners_to_lend.size() && state.total_lent_bytes < target_total_bytes; ++idx) {
      state.total_lent_bytes += owners_to_lend[idx]->LendResidentSlab();
      state.lent_layers.push_back(layers_to_lend[idx]);
    }
  };

  if (!state.dma_stream) {
    int least_prio = 0, greatest_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
      CUDA_CALL_THROW(cudaStreamCreateWithPriority(&state.dma_stream, cudaStreamNonBlocking, greatest_prio));
    } else {
      CUDA_CALL_THROW(cudaStreamCreateWithFlags(&state.dma_stream, cudaStreamNonBlocking));
    }
    for (int b = 0; b < 2; ++b) {
      CUDA_CALL_THROW(cudaEventCreateWithFlags(&state.dma_done_event[b], cudaEventDisableTiming));
      CUDA_CALL_THROW(cudaEventCreateWithFlags(&state.compute_done_event[b], cudaEventDisableTiming));
    }
  }
  int required_hist_stride = std::max(1, num_experts);
  int required_hist_layers = std::max<int>(state.max_hist_layers, static_cast<int>(layer_index) + 1);
  for (const auto& [l_idx, dl] : state.dense_layers) {
    required_hist_stride = std::max(required_hist_stride, dl.num_experts);
    if (l_idx >= 0) {
      required_hist_layers = std::max(required_hist_layers, static_cast<int>(l_idx) + 1);
    }
  }
  if (state.prefill_active && state.hist_dev != nullptr) {
    required_hist_stride = std::max(required_hist_stride, state.hist_expert_stride);
    required_hist_layers = std::max(required_hist_layers, state.hist_layer_cap);
  }
  const size_t required_hist_bytes =
      static_cast<size_t>(required_hist_layers) * static_cast<size_t>(required_hist_stride) * sizeof(int);
  if (!state.hist_dev || state.hist_bytes_cap < required_hist_bytes ||
      state.hist_expert_stride != required_hist_stride || state.hist_layer_cap < required_hist_layers) {
    auto dev_budget = GetCudaDeviceMemoryBudgetByOrdinal(device_id);
    CudaDeviceMemoryBudget::Reservation res;
    if (dev_budget) res = dev_budget->Reserve(required_hist_bytes);
    void* hptr = nullptr;
    CUDA_CALL_THROW(cudaMalloc(&hptr, required_hist_bytes));
    if (res.Active()) res.Commit();
    CUDA_CALL_THROW(cudaMemsetAsync(hptr, 0, required_hist_bytes, exec_stream));
    if (state.prefill_active && state.hist_dev != nullptr &&
        state.hist_layer_cap > 0 && state.hist_expert_stride > 0) {
      const size_t copy_width =
          static_cast<size_t>(std::min(state.hist_expert_stride, required_hist_stride)) * sizeof(int);
      const size_t copy_rows = static_cast<size_t>(std::min(state.hist_layer_cap, required_hist_layers));
      CUDA_CALL_THROW(cudaMemcpy2DAsync(
          hptr, static_cast<size_t>(required_hist_stride) * sizeof(int),
          state.hist_dev, static_cast<size_t>(state.hist_expert_stride) * sizeof(int),
          copy_width, copy_rows, cudaMemcpyDeviceToDevice, exec_stream));
    }
    CUDA_CALL_THROW(cudaStreamSynchronize(exec_stream));
    state.FreeHistDevLocked(device_id);
    state.hist_dev = static_cast<int*>(hptr);
    state.hist_bytes_cap = required_hist_bytes;
    state.hist_expert_stride = required_hist_stride;
    state.hist_layer_cap = required_hist_layers;
  }

  const bool is_first_stage_layer =
      (layer_index == 0) || !state.prefill_active ||
      (!state.dense_layers.empty() && layer_index == state.dense_layers.begin()->first);
  if (is_first_stage_layer) {
    if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SUPPRESS_PREFILL_SPIN", 0) == 1) {
      qmoe::CpuBudgetGroup::Default().EnterPrefillOrAuxPhase(g_shared_spin_pool_ptr.load(std::memory_order_acquire));
    }
    const bool new_turn = consumed_new_turn || ConsumeQMoEPrefillNewTurn(req_session_scope);
    if (new_turn || !state.prefill_active) {
      state.total_prefill_tokens_accum = 0;
      state.buffered_layer[0] = state.buffered_layer[1] = -1;
      state.buffered_pass[0] = state.buffered_pass[1] = -1;
      state.dma_done_recorded[0] = state.dma_done_recorded[1] = false;
      state.compute_done_recorded[0] = state.compute_done_recorded[1] = false;
    }
    const int64_t next_pos = state.total_prefill_tokens_accum + tile_rows;
    const int total_prompt_tokens =
        std::max<int>(QMoEPrefillTotalTokens(req_session_scope, static_cast<int>(next_pos)),
                      static_cast<int>(next_pos));
    const int lend_threshold = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_LEND_THRESHOLD",
#if defined(_WIN32)
                                                                        1024
#else
                                                                        2048
#endif
    );
    const bool allow_proactive_lend =
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_PROACTIVE_LEND",
#if defined(_WIN32)
                                                 0
#else
                                                 1
#endif
                                                 ) == 1;
    int max_cfg_ext_slots = 0;
    if (allow_proactive_lend &&
        (next_pos > lend_threshold || total_prompt_tokens > lend_threshold || tile_rows > lend_threshold)) {
      // Reclaim decode extension slots across all layers before allocating prefill DMA workspace (> 2k prefill).
      std::vector<const QMoEOffload*> ext_owners;
      {
        std::lock_guard<std::mutex> cache_lock(QMoEOffload::SharedLayerCache::Mutex());
        auto& mreg = QMoEOffload::SharedLayerCache::MultiRegistry();
        for (auto& [key, vec] : mreg) {
          if (key.first != device_id) continue;
          for (const auto& weak_cache : vec) {
            auto locked = weak_cache.lock();
            if (locked && locked->owner &&
                (req_session_scope == nullptr || locked->session_scope == req_session_scope)) {
              ext_owners.push_back(locked->owner);
            }
          }
        }
      }
      for (const QMoEOffload* owner : ext_owners) {
        static_cast<void>(owner->ReclaimDecodeExtension());
      }
    } else {
      std::lock_guard<std::mutex> cache_lock(QMoEOffload::SharedLayerCache::Mutex());
      auto& mreg = QMoEOffload::SharedLayerCache::MultiRegistry();
      for (auto& [key, vec] : mreg) {
        if (key.first != device_id) continue;
        for (const auto& weak_cache : vec) {
          auto locked = weak_cache.lock();
          if (locked && locked->owner &&
              (req_session_scope == nullptr || locked->session_scope == req_session_scope)) {
            max_cfg_ext_slots = std::max(max_cfg_ext_slots, locked->owner->configured_decode_extension_slots_);
          }
        }
      }
    }
    if (allow_proactive_lend) {
      if (next_pos > 16384 || total_prompt_tokens > 16384) {
        const size_t high_lend_bytes =
            static_cast<size_t>(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_LEND_HIGH_MIB", 7200)) << 20;
        lend_tail_slabs_up_to(high_lend_bytes);
      } else if (next_pos > 8192 || total_prompt_tokens > 8192) {
        const size_t mid_lend_bytes =
            static_cast<size_t>(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_LEND_MIB", 5400)) << 20;
        lend_tail_slabs_up_to(mid_lend_bytes);
      } else if (total_prompt_tokens > lend_threshold || tile_rows > lend_threshold) {
        const size_t low_lend_bytes =
            static_cast<size_t>(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_LEND_LOW_MIB", 4400)) << 20;
        lend_tail_slabs_up_to(low_lend_bytes);
      } else if (max_cfg_ext_slots > 4 && tile_rows >= 256) {
        // When a large decode extension (> 4 slots/layer, e.g. 24 slots/layer = +1,152 experts = +3.0 GiB) is configured,
        // temporarily lend the excess extension bytes during prefill and restore after prefill scratch is released.
        const size_t ext_lend_bytes =
            static_cast<size_t>(max_cfg_ext_slots - 4) * 48ULL * 2764808ULL;
        lend_tail_slabs_up_to(ext_lend_bytes);
      } else if (has_uncached_cold_experts) {
        const size_t min_ws_lend_bytes =
            static_cast<size_t>(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_LEND_WS_MIB", 1024)) << 20;
        lend_tail_slabs_up_to(min_ws_lend_bytes);
      }
    }
    if (state.total_prefill_tokens_accum == 0 && state.hist_dev != nullptr && state.hist_bytes_cap > 0) {
      CUDA_CALL_THROW(cudaMemsetAsync(state.hist_dev, 0, state.hist_bytes_cap, exec_stream));
    }
    state.total_prefill_tokens_accum += tile_rows;
    state.prefill_active = true;
    g_prefill_dma_active.store(true, std::memory_order_release);
  }

  out_view->prefill_layer_hist_dev =
      (state.hist_dev != nullptr && layer_index >= 0 && layer_index < state.hist_layer_cap &&
       num_experts <= state.hist_expert_stride)
          ? (state.hist_dev + static_cast<size_t>(layer_index) * state.hist_expert_stride)
          : nullptr;

  const int enable_staging_dma = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_ENABLE_PREFILL_STAGING_DMA", 1);
  if (enable_staging_dma == 0 ||
      (!has_uncached_cold_experts && tile_rows <= 2048 && state.workspace_dev == nullptr && state.total_lent_bytes == 0)) {
    return false;
  }

  const size_t fc1_n = static_cast<size_t>(inter_size) * 2;
  const size_t fc1_k = static_cast<size_t>(hidden_size);
  const size_t fc2_n = static_cast<size_t>(hidden_size);
  const size_t fc2_k = static_cast<size_t>(inter_size);

  const bool use_arena_dequant = (tile_rows <= 2048 && state.total_lent_bytes == 0);
  size_t total_ws_bytes = 0;
  const size_t deq_fc1_off = use_arena_dequant
                                 ? 0
                                 : AddSlab(static_cast<size_t>(runner_num_experts) * fc1_n * fc1_k * elem_size, total_ws_bytes);
  const size_t deq_fc2_off = use_arena_dequant
                                 ? 0
                                 : AddSlab(static_cast<size_t>(runner_num_experts) * fc2_n * fc2_k * elem_size, total_ws_bytes);
  size_t stg_fc1_w_off[2]{}, stg_fc2_w_off[2]{}, stg_fc1_s_off[2]{}, stg_fc2_s_off[2]{}, stg_fc1_g_off[2]{}, stg_fc2_g_off[2]{};
  for (int b = 0; b < 2; ++b) {
    stg_fc1_w_off[b] = AddSlab(static_cast<size_t>(runner_num_experts) * fc1_n * (fc1_k / 2), total_ws_bytes);
    stg_fc2_w_off[b] = AddSlab(static_cast<size_t>(runner_num_experts) * fc2_n * (fc2_k / 2), total_ws_bytes);
    stg_fc1_s_off[b] = AddSlab(static_cast<size_t>(runner_num_experts) * fc1_n * (fc1_k / 16), total_ws_bytes);
    stg_fc2_s_off[b] = AddSlab(static_cast<size_t>(runner_num_experts) * fc2_n * (fc2_k / 16), total_ws_bytes);
    stg_fc1_g_off[b] = AddSlab(static_cast<size_t>(num_experts) * sizeof(float), total_ws_bytes);
    stg_fc2_g_off[b] = AddSlab(static_cast<size_t>(num_experts) * sizeof(float) + 512, total_ws_bytes);
  }
  const size_t hist_off = AddSlab(static_cast<size_t>(state.max_hist_layers) * num_experts * sizeof(int), total_ws_bytes);
  state.current_tile_rows = tile_rows;

  bool shrink_oversized_workspace = false;
  if (matched_owner != nullptr && matched_owner->v4_planned_mode_ &&
      matched_owner->v4_policy_.device_working_bytes > 0) {
    const size_t working_budget = matched_owner->v4_policy_.device_working_bytes;
    const size_t dequant_bytes =
        static_cast<size_t>(runner_num_experts) * (fc1_n * fc1_k + fc2_n * fc2_k) * elem_size;
    // One aggregate requirement: the caller's live buffers, the DMA workspace and the dequantized weights, which sit
    // either in that workspace or in the arena but never in both.
    const size_t required_working_bytes =
        qmoe::PrefillWorkingSetBytes(caller_working_bytes, total_ws_bytes, dequant_bytes, !use_arena_dequant);
    if (required_working_bytes > working_budget) {
      if (matched_owner->v4_policy_.device_working_bytes_explicit) {
        ORT_THROW("QMoEOffload prefill working set (", required_working_bytes,
                  " bytes: runner scratch, compaction buffers, DMA staging and dequantized weights) exceeds "
                  "configured session.moe.offload.device_working_bytes limit (",
                  working_budget, " bytes).");
      }
      return false;
    }
    // A workspace left over from an earlier, larger layout stays allocated; release it when keeping it would push the
    // live total over the budget.
    shrink_oversized_workspace =
        state.workspace_dev != nullptr && state.workspace_bytes > total_ws_bytes &&
        qmoe::PrefillWorkingSetBytes(caller_working_bytes, state.workspace_bytes, dequant_bytes,
                                     !use_arena_dequant) > working_budget;
  }

  if (!state.workspace_dev || state.workspace_bytes < total_ws_bytes || shrink_oversized_workspace) {
    auto dev_budget = GetCudaDeviceMemoryBudgetByOrdinal(device_id);
    if (state.workspace_dev) {
      if (dev_budget && state.workspace_bytes > 0) dev_budget->BeginFree(state.workspace_bytes);
      const bool ok = (cudaFree(state.workspace_dev) == cudaSuccess);
      if (dev_budget && state.workspace_bytes > 0) dev_budget->FinishFree(state.workspace_bytes, ok);
      state.workspace_dev = nullptr;
      state.workspace_bytes = 0;
    }
    CudaDeviceMemoryBudget::Reservation ws_res;
    try {
      if (dev_budget) ws_res = dev_budget->Reserve(total_ws_bytes);
    } catch (const std::exception&) {
      lend_tail_slabs_up_to(state.total_lent_bytes + total_ws_bytes + (size_t{512} << 20));
      try {
        if (dev_budget) ws_res = dev_budget->Reserve(total_ws_bytes);
      } catch (const std::exception&) {
        return false;
      }
    }
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, total_ws_bytes);
    if (err != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      // Lend additional tail layers on demand and retry.
      lend_tail_slabs_up_to(state.total_lent_bytes + total_ws_bytes + (size_t{512} << 20));
      if (!ws_res.Active() && dev_budget) {
        try {
          ws_res = dev_budget->Reserve(total_ws_bytes);
        } catch (const std::exception&) {
          return false;
        }
      }
      err = cudaMalloc(&ptr, total_ws_bytes);
      if (err != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return false;
      }
    }
    if (ws_res.Active()) ws_res.Commit();
    state.workspace_dev = static_cast<uint8_t*>(ptr);
    state.workspace_bytes = total_ws_bytes;
    state.buffered_layer[0] = state.buffered_layer[1] = -1;
    state.buffered_pass[0] = state.buffered_pass[1] = -1;
  }
  // Every offset depends on the expert count (global-scale and histogram slabs), so compare the complete layout.
  bool layout_changed = state.workspace_runner_experts != runner_num_experts ||
                        state.workspace_num_experts != num_experts ||
                        state.workspace_hidden != hidden_size ||
                        state.workspace_inter != inter_size ||
                        state.dequant_fc1_offset != deq_fc1_off ||
                        state.dequant_fc2_offset != deq_fc2_off ||
                        state.hist_offset != hist_off;
  for (int b = 0; b < 2 && !layout_changed; ++b) {
    layout_changed = state.staging_fc1_w_offset[b] != stg_fc1_w_off[b] ||
                     state.staging_fc2_w_offset[b] != stg_fc2_w_off[b] ||
                     state.staging_fc1_s_offset[b] != stg_fc1_s_off[b] ||
                     state.staging_fc2_s_offset[b] != stg_fc2_s_off[b] ||
                     state.staging_fc1_g_offset[b] != stg_fc1_g_off[b] ||
                     state.staging_fc2_g_offset[b] != stg_fc2_g_off[b];
  }
  if (layout_changed) {
    CUDA_CALL_THROW(cudaStreamSynchronize(exec_stream));
    CUDA_CALL_THROW(cudaStreamSynchronize(state.dma_stream));
    state.workspace_runner_experts = runner_num_experts;
    state.workspace_num_experts = num_experts;
    state.workspace_hidden = hidden_size;
    state.workspace_inter = inter_size;
    state.dequant_fc1_offset = deq_fc1_off;
    state.dequant_fc2_offset = deq_fc2_off;
    for (int b = 0; b < 2; ++b) {
      state.staging_fc1_w_offset[b] = stg_fc1_w_off[b];
      state.staging_fc2_w_offset[b] = stg_fc2_w_off[b];
      state.staging_fc1_s_offset[b] = stg_fc1_s_off[b];
      state.staging_fc2_s_offset[b] = stg_fc2_s_off[b];
      state.staging_fc1_g_offset[b] = stg_fc1_g_off[b];
      state.staging_fc2_g_offset[b] = stg_fc2_g_off[b];
    }
    state.hist_offset = hist_off;
    state.buffered_layer[0] = state.buffered_layer[1] = -1;
    state.buffered_pass[0] = state.buffered_pass[1] = -1;
  }
#if defined(_WIN32)
  const bool use_host_staging_dma =
      (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_HOST_STAGING_DMA", 1) != 0) ||
      has_uncached_cold_experts || state.total_lent_bytes > 0;
#else
  const bool use_host_staging_dma = has_uncached_cold_experts || state.total_lent_bytes > 0;
#endif
  if (use_host_staging_dma) {
    const size_t hdr_bytes =
        ((static_cast<size_t>(runner_num_experts) * sizeof(int32_t) + 255) & ~size_t{255}) +
        2 * ((static_cast<size_t>(num_experts) * sizeof(float) + 255) & ~size_t{255});
    const size_t host_pass_bytes =
        hdr_bytes +
        static_cast<size_t>(runner_num_experts) *
            (fc1_n * (fc1_k / 2) + fc2_n * (fc2_k / 2) + fc1_n * (fc1_k / 16) + fc2_n * (fc2_k / 16));
    const size_t total_staging_bytes = SafeInt<size_t>(2) * host_pass_bytes;
    if (!state.host_staging[0] || !state.host_staging[1] || state.host_staging_bytes < host_pass_bytes) {
      if (state.dma_stream) {
        static_cast<void>(cudaStreamSynchronize(state.dma_stream));
      }
      state.FreeHostStagingLocked();
      const bool explicit_pinned_cap =
          (matched_owner != nullptr && matched_owner->v4_planned_mode_ && matched_owner->v4_policy_.pinned_bytes_explicit);
      if (matched_owner != nullptr && total_staging_bytes > matched_owner->shared_pinned_limit_) {
        if (explicit_pinned_cap) {
          ORT_THROW("QMoEOffload prefill host staging (2 * ", host_pass_bytes, " = ", total_staging_bytes,
                    " bytes) exceeds configured session.moe.offload.pinned_bytes limit (",
                    matched_owner->shared_pinned_limit_, " bytes).");
        }
        return false;
      }
      auto sess_pinned = (matched_owner && matched_owner->session_controller_)
                             ? matched_owner->session_controller_->PinnedBudget()
                             : nullptr;
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      CudaDeviceMemoryBudget::Reservation sess_res;
      CudaDeviceMemoryBudget::Reservation host_res;
      auto try_reserve_staging = [&]() -> bool {
        try {
          if (sess_pinned) sess_res = sess_pinned->Reserve(total_staging_bytes);
          if (host_ledger) host_res = host_ledger->ReserveAllocated(total_staging_bytes);
          return true;
        } catch (...) {
          sess_res = CudaDeviceMemoryBudget::Reservation{};
          host_res = CudaDeviceMemoryBudget::Reservation{};
          return false;
        }
      };
      if (!try_reserve_staging()) {
        // Reclaim any idle persistent decode pinned buffers in this session before failing prefill staging reservation.
        if (exec_stream) {
          static_cast<void>(cudaStreamSynchronize(exec_stream));
        }
        std::vector<const QMoEOffload*> session_owners;
        {
          std::lock_guard<std::mutex> cache_lock(QMoEOffload::SharedLayerCache::Mutex());
          auto& mreg = QMoEOffload::SharedLayerCache::MultiRegistry();
          for (auto& [key, vec] : mreg) {
            if (key.first != device_id) continue;
            for (const auto& weak_cache : vec) {
              auto locked = weak_cache.lock();
              if (locked && locked->owner &&
                  (req_session_scope == nullptr || locked->session_scope == req_session_scope)) {
                session_owners.push_back(locked->owner);
              }
            }
          }
        }
        for (const QMoEOffload* owner : session_owners) {
          if (owner) {
            owner->ReleasePersistentDecodePinned();
          }
        }
        if (!try_reserve_staging()) {
          if (explicit_pinned_cap) {
            ORT_THROW("QMoEOffload prefill host staging (2 * ", host_pass_bytes, " = ", total_staging_bytes,
                      " bytes) exceeds remaining session.moe.offload.pinned_bytes budget.");
          }
          return false;
        }
      }
      for (int b = 0; b < 2; ++b) {
        void* hptr = nullptr;
        if (cudaHostAlloc(&hptr, host_pass_bytes, cudaHostAllocPortable) == cudaSuccess) {
          state.host_staging[b] = static_cast<uint8_t*>(hptr);
        }
      }
      if (state.host_staging[0] && state.host_staging[1]) {
        if (sess_res.Active()) sess_res.Commit();
        if (host_res.Active()) host_res.Commit();
        state.host_staging_bytes = host_pass_bytes;
        state.host_staging_accounted_bytes = total_staging_bytes;
        state.host_staging_session_budget = std::move(sess_pinned);
      } else {
        for (int b = 0; b < 2; ++b) {
          if (state.host_staging[b]) {
            static_cast<void>(cudaFreeHost(state.host_staging[b]));
            state.host_staging[b] = nullptr;
          }
        }
        state.host_staging_bytes = 0;
        if (explicit_pinned_cap) {
          ORT_THROW("QMoEOffload failed to allocate prefill host staging buffers (", total_staging_bytes, " bytes).");
        }
        return false;
      }
      state.dma_done_recorded[0] = state.dma_done_recorded[1] = false;
    }
  }

  QMoEResidentLayerSlabView res_view{};
  static_cast<void>(TryGetQMoEResidentLayerSlabView(
      device_id, layer_index, num_experts, hidden_size, inter_size, &res_view, exec_stream, fc1_w,
      req_session_scope, &dma_sig));
  state.use_uva_in_dma_pass =
      (res_view.host_fc1_weights != nullptr) &&
      (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_DMA_USE_HOST_UVA", 0) != 0);

  out_view->dequant_fc1_weights = use_arena_dequant ? nullptr : (state.workspace_dev + state.dequant_fc1_offset);
  out_view->dequant_fc2_weights = use_arena_dequant ? nullptr : (state.workspace_dev + state.dequant_fc2_offset);
  out_view->resident_fc1_weights = res_view.fc1_weights;
  out_view->resident_fc1_scales = res_view.fc1_scales;
  out_view->resident_fc2_weights = res_view.fc2_weights;
  out_view->resident_fc2_scales = res_view.fc2_scales;
  out_view->slot_table_dev = res_view.slot_table_dev;
  out_view->host_fc1_weights = res_view.host_fc1_weights;
  out_view->host_fc1_scales = res_view.host_fc1_scales;
  out_view->host_fc2_weights = res_view.host_fc2_weights;
  out_view->host_fc2_scales = res_view.host_fc2_scales;
  out_view->host_expert_stride = res_view.host_expert_stride;
  out_view->host_slot_table_dev = res_view.host_slot_table_dev;
  return true;
}

bool BeginQMoEPrefillDmaPass(
    int device_id, int64_t layer_index, int pass_idx, int /*num_passes*/, int runner_num_experts,
    cudaStream_t exec_stream, QMoEPrefillPassDmaView* out_view,
    const int* expert_active_mask_dev) {
  if (!out_view) return false;
  auto& state = DevicePrefillDmaState::ForDevice(device_id);
  std::lock_guard<std::mutex> lock(state.mutex);
  if (!state.workspace_dev || !state.dma_stream) return false;

  if (pass_idx == 0) {
    auto it = state.dense_layers.find(layer_index);
    const int ne = (it != state.dense_layers.end()) ? it->second.num_experts : 0;
    if (expert_active_mask_dev != nullptr && state.host_staging[0] != nullptr && ne > 0) {
      if (!state.host_active_mask || state.host_active_mask_cap < ne) {
        state.FreeHostActiveMaskLocked();
        const size_t mask_bytes = static_cast<size_t>(ne) * sizeof(int);
        auto sess_pinned = state.host_staging_session_budget;
        auto host_ledger = GetCudaHostPinnedMemoryBudget();
        CudaDeviceMemoryBudget::Reservation sess_res;
        CudaDeviceMemoryBudget::Reservation host_res;
        bool budget_ok = true;
        try {
          if (sess_pinned) sess_res = sess_pinned->Reserve(mask_bytes);
          if (host_ledger) host_res = host_ledger->ReserveAllocated(mask_bytes);
        } catch (...) {
          budget_ok = false;
        }
        void* mptr = nullptr;
        if (budget_ok && cudaHostAlloc(&mptr, mask_bytes, cudaHostAllocPortable) == cudaSuccess) {
          if (sess_res.Active()) sess_res.Commit();
          if (host_res.Active()) host_res.Commit();
          state.host_active_mask = static_cast<int*>(mptr);
          state.host_active_mask_cap = ne;
          state.host_active_mask_accounted_bytes = mask_bytes;
          state.host_active_mask_session_budget = std::move(sess_pinned);
        } else {
          static_cast<void>(cudaGetLastError());
        }
      }
      if (state.host_active_mask && state.host_active_mask_cap >= ne) {
        CUDA_CALL_THROW(cudaMemcpyAsync(state.host_active_mask, expert_active_mask_dev,
                                        static_cast<size_t>(ne) * sizeof(int),
                                        cudaMemcpyDeviceToHost, exec_stream));
        CUDA_CALL_THROW(cudaStreamSynchronize(exec_stream));
        state.active_mask_layer = layer_index;
      } else {
        state.active_mask_layer = -1;
      }
    } else {
      state.active_mask_layer = -1;
    }
  }

  const int cur_buf = pass_idx & 1;
  if (!EnqueuePrefillPassDmaLocked(state, device_id, layer_index, pass_idx, runner_num_experts, cur_buf)) {
    return false;
  }

  CUDA_CALL_THROW(cudaStreamWaitEvent(exec_stream, state.dma_done_event[cur_buf], 0));
  if (state.buffered_compact_pack[cur_buf]) {
    const auto& wl = state.dense_layers.at(layer_index);
    const size_t fc1_n = static_cast<size_t>(wl.inter_size) * 2;
    const size_t fc1_k = static_cast<size_t>(wl.hidden_size);
    const size_t fc2_n = static_cast<size_t>(wl.hidden_size);
    const size_t fc2_k = static_cast<size_t>(wl.inter_size);
    const size_t fc1_w_stride = fc1_n * (fc1_k / 2);
    const size_t fc1_s_stride = fc1_n * (fc1_k / 16);
    const size_t fc2_s_stride = fc2_n * (fc2_k / 16);
    const size_t map_bytes = (static_cast<size_t>(runner_num_experts) * sizeof(int32_t) + 255) & ~size_t{255};
    const size_t g_bytes = (static_cast<size_t>(wl.num_experts) * sizeof(float) + 255) & ~size_t{255};
    const size_t hdr_bytes = map_bytes + 2 * g_bytes;
    const size_t M = static_cast<size_t>(state.buffered_cold_count[cur_buf]);
    const uint8_t* base_dev = state.workspace_dev + state.staging_fc1_w_offset[cur_buf];

    if (!state.use_uva_in_dma_pass) {
      out_view->host_fc1_weights = nullptr;
      out_view->host_fc1_scales = nullptr;
      out_view->host_fc2_weights = nullptr;
      out_view->host_fc2_scales = nullptr;
      out_view->host_expert_stride = 0;
    }
    out_view->host_slot_table_dev = reinterpret_cast<const int*>(base_dev);
    out_view->staging_fc1_global_scales = reinterpret_cast<const float*>(base_dev + map_bytes);
    out_view->staging_fc2_global_scales = reinterpret_cast<const float*>(base_dev + map_bytes + g_bytes);
    out_view->staging_fc1_scales = base_dev + hdr_bytes;
    out_view->staging_fc2_scales = out_view->staging_fc1_scales + M * fc1_s_stride;
    out_view->staging_fc1_weights = out_view->staging_fc2_scales + M * fc2_s_stride;
    out_view->staging_fc2_weights = out_view->staging_fc1_weights + M * fc1_w_stride;
  } else {
    out_view->staging_fc1_weights = state.workspace_dev + state.staging_fc1_w_offset[cur_buf];
    out_view->staging_fc2_weights = state.workspace_dev + state.staging_fc2_w_offset[cur_buf];
    out_view->staging_fc1_scales = state.workspace_dev + state.staging_fc1_s_offset[cur_buf];
    out_view->staging_fc2_scales = state.workspace_dev + state.staging_fc2_s_offset[cur_buf];
    out_view->staging_fc1_global_scales =
        reinterpret_cast<const float*>(state.workspace_dev + state.staging_fc1_g_offset[cur_buf]);
    out_view->staging_fc2_global_scales =
        reinterpret_cast<const float*>(state.workspace_dev + state.staging_fc2_g_offset[cur_buf]);
  }
  return true;
}

void PrefetchNextQMoEPrefillDmaPass(
    int device_id, int64_t layer_index, int pass_idx, int num_passes, int runner_num_experts,
    cudaStream_t exec_stream) {
  if (exec_stream) {
    static_cast<void>(cudaStreamQuery(exec_stream));
  }
  auto& state = DevicePrefillDmaState::ForDevice(device_id);
  std::lock_guard<std::mutex> lock(state.mutex);
  if (!state.workspace_dev || !state.dma_stream) return;
  const int cur_buf = pass_idx & 1;
  int64_t next_layer = -1;
  int next_pass = -1;
  if (pass_idx + 1 < num_passes) {
    next_layer = layer_index;
    next_pass = pass_idx + 1;
  } else if ((num_passes & 1) == 0 && (state.active_mask_layer != layer_index || state.current_tile_rows >= 256)) {
    next_layer = layer_index + 1;
    next_pass = 0;
  }
  if (next_layer >= 0 && state.dense_layers.count(next_layer)) {
    static_cast<void>(EnqueuePrefillPassDmaLocked(
        state, device_id, next_layer, next_pass, runner_num_experts, 1 - cur_buf));
  }
}

void EndQMoEPrefillDmaPassDequant(int device_id, int pass_idx, cudaStream_t exec_stream) {
  auto& state = DevicePrefillDmaState::ForDevice(device_id);
  std::lock_guard<std::mutex> lock(state.mutex);
  if (!state.dma_stream) return;
  const int cur_buf = pass_idx & 1;
  CUDA_CALL_THROW(cudaEventRecord(state.compute_done_event[cur_buf], exec_stream));
  static_cast<void>(cudaStreamQuery(exec_stream));
  state.compute_done_recorded[cur_buf] = true;
  state.buffered_layer[cur_buf] = -1;
  state.buffered_pass[cur_buf] = -1;
}

void FinalizeQMoEPrefillAndSeedDecode(int device_id, cudaStream_t stream, const void* caller_scope) {
  auto& state = DevicePrefillDmaState::ForDevice(device_id);
  std::unique_lock<std::mutex> lock(state.mutex);
  if (caller_scope != nullptr && state.active_session_scope != nullptr &&
      state.active_session_scope != caller_scope) {
    return;
  }
  const bool free_prefill_ws =
      !state.lent_layers.empty() ||
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_FREE_PREFILL_WORKSPACE", 0) == 1;
  if (!state.prefill_active && state.lent_layers.empty() && (!free_prefill_ws || state.workspace_dev == nullptr)) {
    g_prefill_dma_active.store(false, std::memory_order_release);
  }

  const int64_t total_tokens = state.total_prefill_tokens_accum;
  const bool in_warmup = IsInQMoEWarmup(caller_scope);
  auto* run_controls = RunControlsOf(caller_scope);
  const bool handoff_done = run_controls != nullptr && run_controls->ConsumeHandoffDone();
  const bool aborted_previous_prefill =
      !handoff_done && (stream != nullptr) && (state.prefill_active || !state.lent_layers.empty());
  bool is_new_turn_reset = aborted_previous_prefill && !in_warmup;
  if (stream != nullptr && !in_warmup && !handoff_done) {
    const int next_prompt_tokens = QMoEPrefillTotalTokens(caller_scope, 0);
#if defined(_WIN32)
    const int default_reset_on_short = 0;
#else
    const int default_reset_on_short = 1;
#endif
    if ((default_reset_on_short == 1 && next_prompt_tokens < 2048) ||
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_RESET_ON_NEW_TURN", 0) == 1) {
      is_new_turn_reset = true;
    }
    if (next_prompt_tokens > 0) {
      state.last_new_turn_prompt_tokens = next_prompt_tokens;
    }
  }
#if defined(_WIN32)
  const int default_seed_promos = 2;
#else
  const int default_seed_promos = 8;
#endif
  const bool seed_enabled =
      !in_warmup && !is_new_turn_reset && !aborted_previous_prefill && (total_tokens > 0) &&
      (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_PROMOTIONS", default_seed_promos) > 0) &&
      (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_WARM_SEED", 1) == 1);

  if (!seed_enabled && (!is_new_turn_reset || in_warmup) &&
      state.lent_layers.empty() && (!free_prefill_ws || state.workspace_dev == nullptr)) {
    if (state.dma_stream) {
      static_cast<void>(cudaStreamSynchronize(state.dma_stream));
    }
    if (state.host_staging_session_budget != nullptr ||
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_FREE_HOST_STAGING", 0) == 1) {
      state.FreeHostStagingLocked();
      state.FreeHostActiveMaskLocked();
    } else {
      state.dma_done_recorded[0] = state.dma_done_recorded[1] = false;
    }
    qmoe::CpuBudgetGroup::Default().EnterDecodePhase(g_shared_spin_pool_ptr.load(std::memory_order_acquire));
    state.compute_done_recorded[0] = state.compute_done_recorded[1] = false;
    state.buffered_layer[0] = state.buffered_layer[1] = -1;
    state.buffered_pass[0] = state.buffered_pass[1] = -1;
    state.active_mask_layer = -1;
    state.prefill_active = false;
    state.total_prefill_tokens_accum = 0;
    g_prefill_dma_active.store(false, std::memory_order_release);
    return;
  }

  if (state.dma_stream) {
    static_cast<void>(cudaStreamSynchronize(state.dma_stream));
  }
  if (stream) {
    static_cast<void>(cudaStreamSynchronize(stream));
  } else if (state.workspace_dev != nullptr || !state.lent_layers.empty()) {
    static_cast<void>(cudaDeviceSynchronize());
  }

  const int hist_stride = state.hist_expert_stride;
  const int hist_layers = state.hist_layer_cap;
  std::vector<int> host_hist;
  if (seed_enabled && state.hist_dev && hist_stride > 0 && hist_layers > 0 && total_tokens > 0 &&
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_HIST_SEED", 1) == 1) {
    host_hist.resize(static_cast<size_t>(hist_layers) * static_cast<size_t>(hist_stride), 0);
    static_cast<void>(cudaMemcpy(host_hist.data(), state.hist_dev,
                                 host_hist.size() * sizeof(int), cudaMemcpyDeviceToHost));
  }

  // Free the prefill DMA workspace BEFORE restoring lent resident_slab_ allocations so peak HBM never overlaps!
  if (state.workspace_dev && free_prefill_ws) {
    auto dev_budget = GetCudaDeviceMemoryBudgetByOrdinal(device_id);
    if (dev_budget && state.workspace_bytes > 0) dev_budget->BeginFree(state.workspace_bytes);
    const bool ok = (cudaFree(state.workspace_dev) == cudaSuccess);
    if (dev_budget && state.workspace_bytes > 0) dev_budget->FinishFree(state.workspace_bytes, ok);
    state.workspace_dev = nullptr;
    state.workspace_bytes = 0;
    state.workspace_runner_experts = 0;
  }
#if defined(__linux__)
  bool any_bounded_host_cache = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_HOST_CACHE_MIB", 0) > 0;
  if (!any_bounded_host_cache) {
    std::lock_guard<std::mutex> cache_lock(QMoEOffload::SharedLayerCache::Mutex());
    auto& mreg = QMoEOffload::SharedLayerCache::MultiRegistry();
    for (auto& [key, vec] : mreg) {
      if (key.first != device_id) continue;
      for (const auto& weak_cache : vec) {
        auto locked = weak_cache.lock();
        if (locked && locked->owner &&
            (state.active_session_scope == nullptr || locked->session_scope == state.active_session_scope) &&
            locked->owner->host_cache_bytes_ > 0) {
          any_bounded_host_cache = true;
          break;
        }
      }
      if (any_bounded_host_cache) break;
    }
  }
#else
  const bool any_bounded_host_cache = false;
#endif
  if (any_bounded_host_cache || state.host_staging_session_budget != nullptr ||
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_FREE_HOST_STAGING", 0) == 1) {
    state.FreeHostStagingLocked();
    state.FreeHostActiveMaskLocked();
  } else {
    state.dma_done_recorded[0] = state.dma_done_recorded[1] = false;
  }
#if defined(__linux__)
  if (any_bounded_host_cache && state.mmap_touched_layer_mask != 0) {
    auto unmap_range = [](const uint8_t* ptr, size_t bytes) {
      if (!ptr || bytes == 0) return;
      static_cast<void>(qmoe_shared::EvictFileBackedHostPages(ptr, bytes));
    };
    for (const auto& [l_idx, wl] : state.dense_layers) {
      if (l_idx < 0 || l_idx >= 64 || ((state.mmap_touched_layer_mask >> l_idx) & 1u) == 0) continue;
      const size_t fc1_n = static_cast<size_t>(wl.inter_size) * 2;
      const size_t fc1_k = static_cast<size_t>(wl.hidden_size);
      const size_t fc2_n = static_cast<size_t>(wl.hidden_size);
      const size_t fc2_k = static_cast<size_t>(wl.inter_size);
      const size_t ne = static_cast<size_t>(wl.num_experts);
      unmap_range(wl.fc1_w, ne * fc1_n * (fc1_k / 2));
      unmap_range(wl.fc2_w, ne * fc2_n * (fc2_k / 2));
      unmap_range(wl.fc1_s, ne * fc1_n * (fc1_k / 16));
      unmap_range(wl.fc2_s, ne * fc2_n * (fc2_k / 16));
    }
    state.mmap_touched_layer_mask = 0;
  }
#endif
  qmoe::CpuBudgetGroup::Default().EnterDecodePhase(g_shared_spin_pool_ptr.load(std::memory_order_acquire));
  cudaStream_t restore_stream = stream ? stream : state.dma_stream;
  const void* target_scope = state.active_session_scope;
  state.buffered_layer[0] = state.buffered_layer[1] = -1;
  state.buffered_pass[0] = state.buffered_pass[1] = -1;
  state.compute_done_recorded[0] = state.compute_done_recorded[1] = false;
  state.lent_layers.clear();
  state.total_lent_bytes = 0;
  state.prefill_active = false;
  state.total_prefill_tokens_accum = 0;
  g_prefill_dma_active.store(false, std::memory_order_release);
  lock.unlock();

  std::vector<std::pair<int64_t, const QMoEOffload*>> layers;
  {
    std::lock_guard<std::mutex> cache_lock(QMoEOffload::SharedLayerCache::Mutex());
    auto& mreg = QMoEOffload::SharedLayerCache::MultiRegistry();
    for (auto& [key, vec] : mreg) {
      if (key.first != device_id) continue;
      for (const auto& weak_cache : vec) {
        auto locked = weak_cache.lock();
        if (locked && locked->owner &&
            (target_scope == nullptr || locked->session_scope == target_scope)) {
          layers.push_back({key.second, locked->owner});
        }
      }
    }
  }

  std::map<int64_t, const uint8_t*> dense_fc1_by_layer;
  if (!host_hist.empty()) {
    std::lock_guard<std::mutex> dl_lock(state.mutex);
    for (const auto& [dl_idx, dl] : state.dense_layers) {
      dense_fc1_by_layer[dl_idx] = dl.fc1_w;
    }
  }

  std::vector<int> merged_hist;
  for (const auto& [l_idx, owner] : layers) {
    if (total_tokens <= 8192) {
      owner->RestoreDecodeExtensionConfig();
    }
    const int* l_hist = nullptr;
    int share_visits = 1;
    if (!host_hist.empty() && l_idx >= 0 && l_idx < hist_layers && owner->num_experts_ <= hist_stride) {
      const uint8_t* owner_fc1 = owner->nvfp4_fc1_w_ ? static_cast<const uint8_t*>(owner->nvfp4_fc1_w_->DataRaw()) : nullptr;
      if (owner_fc1 != nullptr) {
        merged_hist.assign(static_cast<size_t>(owner->num_experts_), 0);
        share_visits = 0;
        for (const auto& [dl_idx, dl_fc1] : dense_fc1_by_layer) {
          if (dl_fc1 == owner_fc1 && dl_idx >= 0 && dl_idx < hist_layers) {
            const int* src_h = host_hist.data() + static_cast<size_t>(dl_idx) * static_cast<size_t>(hist_stride);
            for (int e = 0; e < owner->num_experts_; ++e) {
              merged_hist[static_cast<size_t>(e)] += src_h[e];
            }
            ++share_visits;
          }
        }
        if (share_visits > 0) {
          l_hist = merged_hist.data();
        } else {
          share_visits = 1;
          l_hist = host_hist.data() + static_cast<size_t>(l_idx) * static_cast<size_t>(hist_stride);
        }
      } else {
        l_hist = host_hist.data() + static_cast<size_t>(l_idx) * static_cast<size_t>(hist_stride);
      }
    }
    const int total_routes = static_cast<int>(total_tokens) * std::max(1, static_cast<int>(owner->k_)) * share_visits;
    owner->RestoreAndSeedResidentSlab(l_hist, total_routes, seed_enabled, restore_stream);
  }
  if (restore_stream) {
    static_cast<void>(cudaStreamSynchronize(restore_stream));
  }
}

void OnQMoEDeviceArenasShrunk(int device_id, const void* session_scope) noexcept {
  try {
    // Only the hand-off the shrunk session itself requested is acted on; another session's prefill state is untouched.
    auto* run_controls = RunControlsOf(session_scope);
    if (run_controls != nullptr && run_controls->ConsumeHandoffDone()) {
      FinalizeQMoEPrefillAndSeedDecode(device_id, nullptr, session_scope);
    }
  } catch (...) {
  }
}

struct QMoEOffload::AsyncTile {
  const QMoEOffload* node = nullptr;
  std::shared_ptr<bool> completed;
  std::shared_ptr<onnxruntime::cuda::QMoEInvocationRecord> invocation;
  int tile_rows = 0;
  const int* host_indices = nullptr;
  const int8_t* host_phases = nullptr;
  bool has_phases = false;
  const void* host_input = nullptr;
  void* host_result = nullptr;
  int32_t* route_rows = nullptr;
  int32_t* route_calls = nullptr;
  int32_t* counts = nullptr;
  IAllocatorUniquePtr<uint8_t> pinned;
  qmoe::CallbackTiming* timing = nullptr;
  qmoe::CallbackTiming::Call trace_call;
  bool persistent = false;
  bool staged_for_run_end = false;
};

namespace {

struct QMoESharedPeerPrefillEngine {
  std::mutex api_mu;
  int primary_device_id = -1;
  int peer_device_id = -1;
  cudaStream_t peer_stream = nullptr;
  cudaEvent_t done_event = nullptr;
  cudaEvent_t primary_consumed_event = nullptr;
  bool primary_consumed_recorded = false;
  onnxruntime::cuda::QMoESessionLandingRing landing_ring;

  size_t tile_byte_cap = 0;
  size_t route_cap = 0;
  size_t scratch_byte_cap = 0;
  uint8_t* d_peer_in = nullptr;
  uint8_t* d_peer_out = nullptr;
  uint8_t* d_peer_scratch = nullptr;

  uint8_t* h_tile_in = nullptr;
  // FP32 partial sums [tile_rows, hidden] so the cross-device combine rounds only once.
  uint8_t* h_tile_out = nullptr;
  void* d_tile_out_on_primary = nullptr;
  float* h_primary_scales = nullptr;
  float* h_peer_scales = nullptr;
  int* h_peer_hit_ids = nullptr;
  int* h_peer_hit_compact = nullptr;
  int* h_peer_stream_ids = nullptr;
  int* h_peer_stream_compact = nullptr;
  size_t stream_meta_cap = 0;

  std::mutex job_mu;
  std::condition_variable job_cv;
  std::condition_variable done_cv;
  std::function<Status()> pending_job;
  Status last_status{Status::OK()};
  bool job_busy = false;
  bool stop_worker = false;
  std::thread worker_thread;

  static constexpr int kStageHelperThreads = 3;
  std::mutex stage_mu;
  std::condition_variable stage_cv;
  std::condition_variable stage_done_cv;
  std::function<void(ptrdiff_t)> stage_fn;
  ptrdiff_t stage_total_tasks = 0;
  std::atomic<ptrdiff_t> stage_next_task{0};
  int stage_active_workers = 0;
  uint64_t stage_epoch = 0;
  bool stop_stage = false;
  std::vector<std::thread> stage_threads;

  ~QMoESharedPeerPrefillEngine() {
    Shutdown();
  }

  void EnsureWorkersStarted() {
    if (!worker_thread.joinable()) {
      stop_worker = false;
      worker_thread = std::thread([this]() {
        for (;;) {
          std::function<Status()> job;
          {
            std::unique_lock<std::mutex> lk(job_mu);
            job_cv.wait(lk, [&]() { return stop_worker || static_cast<bool>(pending_job); });
            if (stop_worker && !pending_job) return;
            job = std::move(pending_job);
            pending_job = nullptr;
            job_busy = true;
          }
          Status st = Status::OK();
          try {
            st = job();
          } catch (const std::exception& ex) {
            st = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload peer prefill worker exception: ", ex.what());
          }
          {
            std::lock_guard<std::mutex> lk(job_mu);
            last_status = std::move(st);
            job_busy = false;
          }
          done_cv.notify_all();
        }
      });
    }
    if (stage_threads.empty()) {
      stop_stage = false;
      stage_threads.reserve(kStageHelperThreads);
      for (int w = 0; w < kStageHelperThreads; ++w) {
        stage_threads.emplace_back([this]() {
          uint64_t seen_epoch = 0;
          for (;;) {
            std::function<void(ptrdiff_t)> fn;
            ptrdiff_t total = 0;
            {
              std::unique_lock<std::mutex> lk(stage_mu);
              stage_cv.wait(lk, [&]() { return stop_stage || stage_epoch != seen_epoch; });
              if (stop_stage) return;
              seen_epoch = stage_epoch;
              fn = stage_fn;
              total = stage_total_tasks;
            }
            for (;;) {
              const ptrdiff_t idx = stage_next_task.fetch_add(1, std::memory_order_relaxed);
              if (idx >= total) break;
              fn(idx);
            }
            {
              std::lock_guard<std::mutex> lk(stage_mu);
              if (--stage_active_workers == 0) {
                stage_done_cv.notify_all();
              }
            }
          }
        });
      }
    }
  }

  template <typename Fn>
  void ParallelStage(ptrdiff_t num_tasks, Fn&& fn) {
    if (num_tasks <= 0) return;
    if (num_tasks == 1 || stage_threads.empty()) {
      for (ptrdiff_t i = 0; i < num_tasks; ++i) fn(i);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(stage_mu);
      stage_fn = [&](ptrdiff_t idx) { fn(idx); };
      stage_total_tasks = num_tasks;
      stage_next_task.store(0, std::memory_order_relaxed);
      stage_active_workers = static_cast<int>(stage_threads.size());
      ++stage_epoch;
    }
    stage_cv.notify_all();
    for (;;) {
      const ptrdiff_t idx = stage_next_task.fetch_add(1, std::memory_order_relaxed);
      if (idx >= num_tasks) break;
      fn(idx);
    }
    {
      std::unique_lock<std::mutex> lk(stage_mu);
      stage_done_cv.wait(lk, [&]() { return stage_active_workers == 0; });
      stage_fn = nullptr;
    }
  }

  // `req_tile_bytes` sizes the 16-bit input activations; the FP32 partial output takes twice that.
  Status EnsureCapacity(int prim_dev, int p_dev, size_t req_tile_bytes, size_t req_routes,
                        size_t req_stream_meta_ints, size_t req_scratch_bytes) {
    EnsureWorkersStarted();
    primary_device_id = prim_dev;
    peer_device_id = p_dev;

    int prev_dev = -1;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    auto restore = gsl::finally([prev_dev, has_prev]() {
      if (has_prev) static_cast<void>(cudaSetDevice(prev_dev));
    });

    CUDA_RETURN_IF_ERROR(cudaSetDevice(prim_dev));
    if (!primary_consumed_event) {
      CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&primary_consumed_event, cudaEventDisableTiming));
    }

    CUDA_RETURN_IF_ERROR(cudaSetDevice(p_dev));
    if (!peer_stream) {
      CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking));
    }
    if (!done_event) {
      CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming));
    }

    if (req_tile_bytes > tile_byte_cap) {
      if (peer_stream) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(peer_stream));
      if (primary_consumed_recorded && primary_consumed_event) {
        CUDA_RETURN_IF_ERROR(cudaSetDevice(prim_dev));
        CUDA_RETURN_IF_ERROR(cudaEventSynchronize(primary_consumed_event));
        CUDA_RETURN_IF_ERROR(cudaSetDevice(p_dev));
        primary_consumed_recorded = false;
      }
      if (d_peer_in) {
        static_cast<void>(cudaFree(d_peer_in));
        d_peer_in = nullptr;
      }
      if (d_peer_out) {
        static_cast<void>(cudaFree(d_peer_out));
        d_peer_out = nullptr;
      }
      if (h_tile_in) {
        static_cast<void>(cudaFreeHost(h_tile_in));
        h_tile_in = nullptr;
      }
      if (h_tile_out) {
        static_cast<void>(cudaFreeHost(h_tile_out));
        h_tile_out = nullptr;
        d_tile_out_on_primary = nullptr;
      }
      CUDA_RETURN_IF_ERROR(cudaMalloc(reinterpret_cast<void**>(&d_peer_in), req_tile_bytes));
      CUDA_RETURN_IF_ERROR(cudaMalloc(reinterpret_cast<void**>(&d_peer_out), req_tile_bytes * 2));
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(reinterpret_cast<void**>(&h_tile_in), req_tile_bytes, cudaHostAllocPortable));
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(
          reinterpret_cast<void**>(&h_tile_out), req_tile_bytes * 2, cudaHostAllocMapped | cudaHostAllocPortable));
      CUDA_RETURN_IF_ERROR(cudaSetDevice(prim_dev));
      CUDA_RETURN_IF_ERROR(cudaHostGetDevicePointer(&d_tile_out_on_primary, h_tile_out, 0));
      CUDA_RETURN_IF_ERROR(cudaSetDevice(p_dev));
      tile_byte_cap = req_tile_bytes;
    }

    if (req_scratch_bytes > scratch_byte_cap) {
      if (peer_stream) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(peer_stream));
      if (d_peer_scratch) {
        static_cast<void>(cudaFree(d_peer_scratch));
        d_peer_scratch = nullptr;
      }
      CUDA_RETURN_IF_ERROR(cudaMalloc(reinterpret_cast<void**>(&d_peer_scratch), req_scratch_bytes));
      scratch_byte_cap = req_scratch_bytes;
    }

    if (req_routes > route_cap) {
      if (peer_stream) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(peer_stream));
      for (void** p : {reinterpret_cast<void**>(&h_primary_scales),
                       reinterpret_cast<void**>(&h_peer_scales),
                       reinterpret_cast<void**>(&h_peer_hit_ids),
                       reinterpret_cast<void**>(&h_peer_hit_compact)}) {
        if (*p) {
          static_cast<void>(cudaFreeHost(*p));
          *p = nullptr;
        }
      }
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(
          reinterpret_cast<void**>(&h_primary_scales), req_routes * sizeof(float), cudaHostAllocPortable));
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(
          reinterpret_cast<void**>(&h_peer_scales), req_routes * sizeof(float), cudaHostAllocPortable));
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(
          reinterpret_cast<void**>(&h_peer_hit_ids), req_routes * sizeof(int), cudaHostAllocPortable));
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(
          reinterpret_cast<void**>(&h_peer_hit_compact), req_routes * sizeof(int), cudaHostAllocPortable));
      route_cap = req_routes;
    }

    if (req_stream_meta_ints > stream_meta_cap) {
      if (peer_stream) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(peer_stream));
      if (h_peer_stream_ids) {
        static_cast<void>(cudaFreeHost(h_peer_stream_ids));
        h_peer_stream_ids = nullptr;
      }
      if (h_peer_stream_compact) {
        static_cast<void>(cudaFreeHost(h_peer_stream_compact));
        h_peer_stream_compact = nullptr;
      }
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(
          reinterpret_cast<void**>(&h_peer_stream_ids), req_stream_meta_ints * sizeof(int), cudaHostAllocPortable));
      CUDA_RETURN_IF_ERROR(cudaHostAlloc(
          reinterpret_cast<void**>(&h_peer_stream_compact), req_stream_meta_ints * sizeof(int), cudaHostAllocPortable));
      stream_meta_cap = req_stream_meta_ints;
    }
    return Status::OK();
  }

  void Post(std::function<Status()> job) {
    {
      std::lock_guard<std::mutex> lk(job_mu);
      pending_job = std::move(job);
      job_busy = true;
    }
    job_cv.notify_one();
  }

  Status Wait() {
    std::unique_lock<std::mutex> lk(job_mu);
    done_cv.wait(lk, [&]() { return !job_busy && !pending_job; });
    return last_status;
  }

  void Shutdown() noexcept {
    {
      std::lock_guard<std::mutex> lk(job_mu);
      stop_worker = true;
    }
    job_cv.notify_all();
    if (worker_thread.joinable()) worker_thread.join();

    {
      std::lock_guard<std::mutex> lk(stage_mu);
      stop_stage = true;
    }
    stage_cv.notify_all();
    for (auto& t : stage_threads) {
      if (t.joinable()) t.join();
    }
    stage_threads.clear();

    landing_ring.Shutdown();

    int prev_dev = -1;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (primary_device_id >= 0 && primary_consumed_event) {
      if (cudaSetDevice(primary_device_id) == cudaSuccess) {
        static_cast<void>(cudaEventDestroy(primary_consumed_event));
      }
      primary_consumed_event = nullptr;
      primary_consumed_recorded = false;
    }
    if (peer_device_id >= 0 && cudaSetDevice(peer_device_id) == cudaSuccess) {
      if (peer_stream) {
        static_cast<void>(cudaStreamSynchronize(peer_stream));
        static_cast<void>(cudaStreamDestroy(peer_stream));
        peer_stream = nullptr;
      }
      if (done_event) {
        static_cast<void>(cudaEventDestroy(done_event));
        done_event = nullptr;
      }
      if (d_peer_in) {
        static_cast<void>(cudaFree(d_peer_in));
        d_peer_in = nullptr;
      }
      if (d_peer_out) {
        static_cast<void>(cudaFree(d_peer_out));
        d_peer_out = nullptr;
      }
      if (d_peer_scratch) {
        static_cast<void>(cudaFree(d_peer_scratch));
        d_peer_scratch = nullptr;
      }
    }
    for (void** p : {reinterpret_cast<void**>(&h_tile_in),
                     reinterpret_cast<void**>(&h_tile_out),
                     reinterpret_cast<void**>(&h_primary_scales),
                     reinterpret_cast<void**>(&h_peer_scales),
                     reinterpret_cast<void**>(&h_peer_hit_ids),
                     reinterpret_cast<void**>(&h_peer_hit_compact),
                     reinterpret_cast<void**>(&h_peer_stream_ids),
                     reinterpret_cast<void**>(&h_peer_stream_compact)}) {
      if (*p) {
        static_cast<void>(cudaFreeHost(*p));
        *p = nullptr;
      }
    }
    d_tile_out_on_primary = nullptr;
    tile_byte_cap = 0;
    route_cap = 0;
    scratch_byte_cap = 0;
    stream_meta_cap = 0;
    if (has_prev) static_cast<void>(cudaSetDevice(prev_dev));
  }

  static QMoESharedPeerPrefillEngine& ForDevices(int primary_dev, int peer_dev) {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    auto& entry = Registry()[{primary_dev, peer_dev}];
    if (!entry) {
      entry = std::make_unique<QMoESharedPeerPrefillEngine>();
      entry->primary_device_id = primary_dev;
      entry->peer_device_id = peer_dev;
    }
    return *entry;
  }

  static void ReleaseAll() noexcept {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    for (auto& [k, v] : Registry()) {
      if (v) v->Shutdown();
    }
  }

 private:
  static std::mutex& RegistryMutex() {
    static std::mutex m;
    return m;
  }
  static std::map<std::pair<int, int>, std::unique_ptr<QMoESharedPeerPrefillEngine>>& Registry() {
    static std::map<std::pair<int, int>, std::unique_ptr<QMoESharedPeerPrefillEngine>> reg;
    return reg;
  }
};

}  // namespace

struct QMoEOffload::PersistentDecodeState {
  ResidentSlab scratch;
  size_t scratch_bytes = 0;
  PinnedBuffer pinned;
  size_t pinned_bytes = 0;
  size_t pinned_accounted_bytes = 0;
  std::shared_ptr<CudaDeviceMemoryBudget> session_pinned_budget;
  uint64_t* doorbell_seq_dev = nullptr;
  volatile uint64_t* doorbell_req_host = nullptr;
  volatile uint64_t* doorbell_done_host = nullptr;
  volatile int32_t* doorbell_tile_rows_host = nullptr;
  volatile uint64_t* peer_doorbell_req_host = nullptr;
  volatile uint64_t* peer_doorbell_done_host = nullptr;
  std::array<uint8_t*, onnxruntime::moe_offload::kMaxPeerMoeDevices> d_pinned_on_peer{};
  std::array<volatile uint64_t*, onnxruntime::moe_offload::kMaxPeerMoeDevices> d_peer_req_on_peer{};
  std::array<volatile uint64_t*, onnxruntime::moe_offload::kMaxPeerMoeDevices> d_peer_done_on_peer{};
  size_t last_host_index_offset = 0;
  size_t last_host_input_offset = 0;
  size_t last_host_result_offset = 0;
  QMoEOffloadTelemetry* telemetry = nullptr;
  uint64_t cpu_doorbell_wakeups = 0;
  int32_t* pinned_slot_table = nullptr;
  uint64_t last_serviced_seq = 0;
  uint64_t launched_seq = 0;
  uint64_t last_promoted_seq = 0;
  std::shared_ptr<bool> completed;
  std::shared_ptr<onnxruntime::cuda::QMoEInvocationRecord> invocation_rec;
  std::unique_ptr<AsyncTile> tile;
  bool registered_with_doorbell = false;
  const __nv_bfloat16* deferred_wave_output = nullptr;
  const __nv_bfloat16* deferred_host_result = nullptr;
  const int* deferred_hit_flag = nullptr;
  __nv_bfloat16* deferred_contributions = nullptr;
  const float* deferred_scales = nullptr;
  const int* deferred_identity = nullptr;
  __nv_bfloat16* deferred_routed_out = nullptr;
  int deferred_routes = 0;
  int deferred_tile_rows = 0;

  void ReleasePinned(bool context_ok = true) noexcept {
    if (pinned) {
      if (context_ok) {
        pinned.reset();
      } else {
        static_cast<void>(pinned.release());
      }
    }
    if (pinned_accounted_bytes > 0) {
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      if (session_pinned_budget) session_pinned_budget->BeginFree(pinned_accounted_bytes);
      if (host_ledger) host_ledger->BeginFreeAllocated(pinned_accounted_bytes);
      if (host_ledger) host_ledger->FinishFreeAllocated(pinned_accounted_bytes, context_ok);
      if (session_pinned_budget) session_pinned_budget->FinishFree(pinned_accounted_bytes, context_ok);
      pinned_accounted_bytes = 0;
    }
    session_pinned_budget.reset();
    pinned_bytes = 0;
    doorbell_req_host = nullptr;
    doorbell_done_host = nullptr;
    doorbell_tile_rows_host = nullptr;
    peer_doorbell_req_host = nullptr;
    peer_doorbell_done_host = nullptr;
    d_pinned_on_peer.fill(nullptr);
    d_peer_req_on_peer.fill(nullptr);
    d_peer_done_on_peer.fill(nullptr);
    pinned_slot_table = nullptr;
  }

  ~PersistentDecodeState() {
    ReleasePinned(true);
  }
};

class QMoEOffload::DoorbellService {
 public:
  enum PromoState : int {
    kPromoIdle = 0,
    kPromoQueued = 1,
    kPromoEnqueued = 2,
  };

  static DoorbellService& Instance() {
    static DoorbellService instance;
    return instance;
  }

  void RegisterNode(const QMoEOffload* node) {
    if (!node) return;
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (std::find(nodes_.begin(), nodes_.end(), node) == nodes_.end()) {
      nodes_.push_back(node);
    }
    if (!worker_started_) {
      worker_started_ = true;
#if defined(_WIN32)
      const int default_cross_layer_promo = 0;
#else
      const int default_cross_layer_promo = 0;
#endif
      cross_layer_promo_enabled_ =
          ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_CROSS_LAYER_PROMO", default_cross_layer_promo) == 1;
      if (cross_layer_promo_enabled_ && !promo_bounce_buf_) {
        constexpr size_t kBounceBytes = 3u * 1024u * 1024u;
        void* hptr = nullptr;
        if (cudaHostAlloc(&hptr, kBounceBytes, cudaHostAllocPortable) == cudaSuccess) {
          promo_bounce_buf_ = static_cast<uint8_t*>(hptr);
          promo_bounce_cap_ = kBounceBytes;
        } else {
          static_cast<void>(cudaGetLastError());
        }
      }
      worker_ = std::thread([this] { Loop(); });
      if (cross_layer_promo_enabled_) {
        promo_worker_ = std::thread([this] { PromoLoop(); });
      }
    }
  }

  void CancelPendingPromo(const QMoEOffload* node = nullptr) noexcept {
    while (promo_state_.load(std::memory_order_acquire) == kPromoQueued) {
      std::this_thread::yield();
    }
    if (promo_state_.load(std::memory_order_acquire) == kPromoEnqueued) {
      if (node == nullptr || promo_req_.node == node) {
        if (promo_req_.node && promo_req_.node->promo_stream_) {
          static_cast<void>(cudaStreamSynchronize(promo_req_.node->promo_stream_));
        }
        promo_req_ = CrossLayerPromoRequest{};
        promo_state_.store(kPromoIdle, std::memory_order_release);
      }
    }
  }

  void ResetForNewTurn() noexcept {
    std::unique_lock<std::mutex> lock(mutex_);
    CancelPendingPromo(nullptr);
    cursor_ = 0;
  }

  void UnregisterNode(const QMoEOffload* node) noexcept {
    if (!node) return;
    std::unique_lock<std::mutex> lock(mutex_);
    CancelPendingPromo(node);
    service_done_cv_.wait(lock, [this, node] { return servicing_node_ != node; });
    RetireCompletedZeroCold(node);
    nodes_.erase(std::remove(nodes_.begin(), nodes_.end(), node), nodes_.end());
    if (cursor_ >= nodes_.size()) cursor_ = 0;
  }

  void WaitForNodeIdle(const QMoEOffload* node) noexcept {
    if (!node) return;
    std::unique_lock<std::mutex> lock(mutex_);
    CancelPendingPromo(node);
    service_done_cv_.wait(lock, [this, node] { return servicing_node_ != node; });
  }

  // Hides the node's doorbell from the worker before the pinned buffer that holds it is released. The worker polls
  // and claims a doorbell under mutex_, so clearing the pointers and the claimed sequence here, after any service in
  // progress has finished, leaves no window in which it can read the buffer or service the node through it. Resetting
  // the claimed sequence alone is not enough: the host request counter keeps its old value until the buffer is gone,
  // so a poll in between would see a request that was never made.
  void DetachNode(const QMoEOffload* node) noexcept {
    if (!node) return;
    std::unique_lock<std::mutex> lock(mutex_);
    CancelPendingPromo(node);
    service_done_cv_.wait(lock, [this, node] { return servicing_node_ != node; });
    RetireCompletedZeroCold(node);
    if (node->decode_state_) {
      node->decode_state_->doorbell_req_host = nullptr;
      node->decode_state_->doorbell_done_host = nullptr;
      node->decode_state_->doorbell_tile_rows_host = nullptr;
      node->decode_state_->last_serviced_seq = 0;
    }
  }

  bool CrossLayerPromotionEnabled() const noexcept {
    return cross_layer_promo_enabled_;
  }

  void NotifyPending(size_t count = 1) noexcept {
    pending_.fetch_add(count, std::memory_order_release);
    if (sleeping_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(cv_mutex_);
      cv_.notify_one();
    }
  }

  // Stops and joins both workers and returns the service to its freshly constructed state, so a later RegisterNode
  // starts new ones. Provider teardown calls this before the library unloads: joined by the static destructor instead,
  // the workers would be waited on under the Windows loader lock that their own exit needs. Returns false and does
  // nothing while any node is still registered, because that node's doorbell would no longer be serviced.
  bool Shutdown() noexcept {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!nodes_.empty()) return false;
    }
    // Joined without mutex_: the workers take it on every iteration.
    StopWorkers();
    std::lock_guard<std::mutex> lock(mutex_);
    cursor_ = 0;
    servicing_node_ = nullptr;
    promo_req_ = CrossLayerPromoRequest{};
    promo_state_.store(kPromoIdle, std::memory_order_release);
    pending_.store(0, std::memory_order_release);
    stop_.store(false, std::memory_order_release);
    worker_started_ = false;
    return true;
  }

  void RetirePending(size_t count) noexcept {
    qmoe::RetirePendingNotifications(pending_, count);
  }

  // The caller holds mutex_ and has waited for this node's worker service to finish.
  void RetireCompletedZeroCold(const QMoEOffload* node) noexcept {
    if (!node->decode_state_ ||
        !node->decode_state_->doorbell_req_host || !node->decode_state_->doorbell_done_host) {
      return;
    }
    if (qmoe::RetireCompletedZeroColdRequests(
            *node->decode_state_->doorbell_req_host, *node->decode_state_->doorbell_done_host,
            node->decode_state_->last_serviced_seq, pending_) > 0) {
      if (node->decode_state_->invocation_rec) node->decode_state_->invocation_rec->MarkCpuDone();
    }
  }

  ~DoorbellService() {
    StopWorkers();
  }

 private:
  void StopWorkers() noexcept {
    stop_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(cv_mutex_);
      cv_.notify_all();
    }
    {
      std::lock_guard<std::mutex> plock(promo_cv_mutex_);
      promo_cv_.notify_all();
    }
    if (worker_.joinable()) {
      worker_.join();
    }
    if (promo_worker_.joinable()) {
      promo_worker_.join();
    }
    if (promo_bounce_buf_) {
      static_cast<void>(cudaFreeHost(promo_bounce_buf_));
      promo_bounce_buf_ = nullptr;
    }
  }

  void PromoLoop() {
    qmoe::NameCurrentThread("qmoe-promo");
    constexpr size_t kBounceBytes = 3u * 1024u * 1024u;
    while (!stop_.load(std::memory_order_relaxed)) {
      if (promo_state_.load(std::memory_order_acquire) == kPromoQueued) {
        if (!promo_bounce_buf_) {
          void* hptr = nullptr;
          if (cudaHostAlloc(&hptr, kBounceBytes, cudaHostAllocPortable) == cudaSuccess) {
            promo_bounce_buf_ = static_cast<uint8_t*>(hptr);
            promo_bounce_cap_ = kBounceBytes;
          } else {
            static_cast<void>(cudaGetLastError());
          }
        }
        bool ok = false;
        if (promo_bounce_buf_ && promo_req_.node != nullptr) {
          ok = promo_req_.node->ExecuteCrossLayerPromotionDma(
              promo_req_, promo_bounce_buf_, promo_bounce_cap_);
        }
        promo_state_.store(ok ? kPromoEnqueued : kPromoIdle, std::memory_order_release);
        continue;
      }
      std::unique_lock<std::mutex> plock(promo_cv_mutex_);
      promo_cv_.wait(plock, [this] {
        return stop_.load(std::memory_order_relaxed) ||
               promo_state_.load(std::memory_order_acquire) == kPromoQueued;
      });
    }
  }

  void Loop() {
    qmoe::NameCurrentThread("qmoe-doorbell");
    const int decode_spin_us = SharedPoolDecodeSpinUs();
#if defined(_WIN32)
    {
      const int default_pool_threads =
          std::clamp(qmoe::DiscoverPhysicalCoreCount(), 1, 64);
      const int threads = std::clamp(
          ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_THREADS", default_pool_threads), 1, 256);
      const int cpu0 = SharedSpinPool(threads).CpuForWorker(0);
      if (cpu0 >= 0 && cpu0 < static_cast<int>(sizeof(DWORD_PTR) * 8)) {
        static_cast<void>(SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu0));
      }
    }
#endif
    auto idle_since = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    while (!stop_.load(std::memory_order_relaxed)) {
      const QMoEOffload* ready_node = nullptr;
      size_t serviced_notifications = 1;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t n = nodes_.size();
        for (size_t step = 0; step < n; ++step) {
          const size_t idx = (cursor_ + step) % n;
          const QMoEOffload* node = nodes_[idx];
          if (!node || !node->decode_state_ || !node->decode_state_->doorbell_req_host) continue;
          const uint64_t req = *node->decode_state_->doorbell_req_host;
          if (req > node->decode_state_->last_serviced_seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const size_t notifications = static_cast<size_t>(req - node->decode_state_->last_serviced_seq);
            node->decode_state_->last_serviced_seq = req;
            if (node->decode_state_->doorbell_done_host &&
                *node->decode_state_->doorbell_done_host >= req) {
              if (node->decode_state_->invocation_rec) node->decode_state_->invocation_rec->MarkCpuDone();
              RetirePending(notifications);
              continue;
            }
            if (node->v4_policy_.skip_zero_cold_doorbell) serviced_notifications = notifications;
            cursor_ = (idx + 1) % n;
            // Cross-layer async cold-expert prefetch: while Layer `idx` is about to compute on CPU/GPU,
            // start an async H2D DMA copy on `promo_worker_` for a lookahead node 2..4 layers ahead (`idx + d`),
            // so cold expert data copy and compute execute in parallel. The registry is shared by every session,
            // so only later layers of the servicing node's own session qualify.
            if (cross_layer_promo_enabled_ && n >= 4 &&
                promo_state_.load(std::memory_order_acquire) == kPromoIdle) {
              const qmoe::CrossLayerSite servicing_site = node->DescribeCrossLayerSite();
              for (size_t d = 2; d <= 4 && d < n; ++d) {
                const QMoEOffload* lookahead = nodes_[(idx + d) % n];
                if (lookahead && qmoe::IsCrossLayerLookaheadTarget(servicing_site, lookahead->DescribeCrossLayerSite()) &&
                    lookahead->TryPrepareCrossLayerPromotion(&promo_req_)) {
                  promo_state_.store(kPromoQueued, std::memory_order_release);
                  {
                    std::lock_guard<std::mutex> plock(promo_cv_mutex_);
                    promo_cv_.notify_one();
                  }
                  break;
                }
              }
            }
            ready_node = node;
            servicing_node_ = node;
            break;
          }
        }
      }
      if (ready_node != nullptr) {
        // Execute CPU cold expert service outside DoorbellService::mutex_ so independent stages/sessions
        // never block on the registry mutex during CPU computation or storage reads (F16).
        ready_node->ServiceDoorbell();
        {
          std::lock_guard<std::mutex> lock(mutex_);
          servicing_node_ = nullptr;
          service_done_cv_.notify_all();
        }
        RetirePending(serviced_notifications);
        idle_since = std::chrono::steady_clock::now();
        spins = 0;
        continue;
      }
      if (pending_.load(std::memory_order_acquire) > 0) {
#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
        continue;
      }
      ++spins;
#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
      _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      if ((spins & 0x3ff) == 0) {
        const int spin_us =
            (qmoe::CpuBudgetGroup::Default().CurrentPhase() == qmoe::CpuBudgetGroup::Phase::kPrefillOrAux)
                ? 0
                : decode_spin_us;
        if (std::chrono::steady_clock::now() - idle_since > std::chrono::microseconds(spin_us)) {
          std::unique_lock<std::mutex> cv_lock(cv_mutex_);
          sleeping_.store(true, std::memory_order_seq_cst);
          cv_.wait(cv_lock, [this] {
            return stop_.load(std::memory_order_relaxed) || pending_.load(std::memory_order_acquire) > 0;
          });
          sleeping_.store(false, std::memory_order_seq_cst);
          idle_since = std::chrono::steady_clock::now();
          spins = 0;
        }
      }
    }
  }

  std::mutex lifecycle_mutex_;  // serializes starting the workers (RegisterNode) with Shutdown; taken before mutex_
  std::mutex mutex_;
  std::condition_variable service_done_cv_;
  const QMoEOffload* servicing_node_ = nullptr;
  std::vector<const QMoEOffload*> nodes_;
  size_t cursor_ = 0;
  std::atomic<size_t> pending_{0};
  std::atomic<bool> sleeping_{false};
  std::atomic<bool> stop_{false};
  bool worker_started_ = false;
  bool cross_layer_promo_enabled_ = true;
  std::atomic<int> promo_state_{kPromoIdle};
  CrossLayerPromoRequest promo_req_{};
  uint8_t* promo_bounce_buf_ = nullptr;
  size_t promo_bounce_cap_ = 0;
  std::mutex promo_cv_mutex_;
  std::condition_variable promo_cv_;
  std::thread promo_worker_;
  std::mutex cv_mutex_;
  std::condition_variable cv_;
  std::thread worker_;

 public:
  void CheckAndCommitBeforeDoorbellRelease(const QMoEOffload* current_node) noexcept {
    if (!cross_layer_promo_enabled_ || promo_state_.load(std::memory_order_acquire) != kPromoEnqueued) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (nodes_.size() < 2) return;
    const QMoEOffload* target_node = promo_req_.node;
    if (!target_node || target_node == current_node ||
        std::find(nodes_.begin(), nodes_.end(), target_node) == nodes_.end()) {
      return;
    }
    // Publish only for a later layer of the servicing layer's own session that has not classified its routes for
    // this step. Anything else still depends on the old placement, so the request waits for the next boundary.
    if (!qmoe::CanPublishCrossLayerPromotion(current_node->DescribeCrossLayerSite(),
                                             target_node->DescribeCrossLayerSite())) {
      return;
    }
    // A placement change since the request was planned (a promotion run by the target itself) invalidates its
    // slots; wait for the staged copy before dropping it so it cannot land in a reused slot.
    if (promo_req_.placement_epoch != target_node->placement_epoch_) {
      CancelPendingPromo(target_node);
      return;
    }
    if (target_node->TryCommitCrossLayerPromotion(promo_req_)) {
      promo_req_ = CrossLayerPromoRequest{};
      promo_state_.store(kPromoIdle, std::memory_order_release);
    }
  }
};

QMoEOffload::LiveBackendCount::LiveBackendCount() noexcept {
  g_live_offload_backends.fetch_add(1, std::memory_order_acq_rel);
}

QMoEOffload::LiveBackendCount::~LiveBackendCount() {
  if (g_live_offload_backends.fetch_sub(1, std::memory_order_acq_rel) == 1) {
#if defined(_WIN32)
    MappedPrefetchService::Instance().Shutdown();
#endif
  }
}

namespace {
// Direct file-mapped QMoE backends by (session controller, layer index), so a layer can queue the read-ahead of the next
// layer's streamed experts. Entries are added on a backend's first large prefill and removed by its destructor; lookups
// hold the mutex while they use the backend, so it cannot be destroyed in between.
std::mutex g_mapped_layers_mutex;
std::map<std::pair<const void*, int64_t>, const QMoEOffload*> g_mapped_layers;

// Nodes whose streamed experts QMoEStreamLookahead can prestage, by (session controller, layer index), so a layer can
// post the next one's job. Entries are added at initialization and removed by the destructor; PostStreamLookahead
// holds the mutex while it reads a node and posts its job, so the node cannot be destroyed in between.
std::mutex g_stream_lookahead_mutex;
std::map<std::pair<const void*, int64_t>, const QMoEOffload*> g_stream_lookahead_layers;

// Calls of at least this many rows post lookahead jobs; smaller calls (decode) end a device lookahead loan.
int StreamLookaheadMinRows() {
  static const int rows = std::max(1, ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_LOOKAHEAD_MIN_ROWS", 2048));
  return rows;
}

// Calls of at least this many rows borrow the device lookahead buffer from the expert caches: in smaller prefills the
// experts the loan evicts cost more to stream than the prestaging saves.
int StreamLookaheadDeviceMinRows() {
  return std::max(1, ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_LOOKAHEAD_DEVICE_MIN_ROWS", 12288));
}

// Device jobs prestage the next layer's experts most likely first and skip those its routing leaves unused. Host jobs
// keep the expert order: there the unused experts cost no DMA, and likelihood order would put all rarely routed experts
// into the last waves, whose GEMMs then run on few rows.
bool StreamLookaheadSelective() {
  static const bool selective = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_LOOKAHEAD_SELECT", 1) == 1;
  return selective;
}
}  // namespace

bool QMoEOffload::StreamLookaheadEligible() const noexcept {
  // Banks already registered as host ranges DMA straight from their source tensors, so prestaging would only add a
  // redundant pinned copy.
  return nvfp4_mode_ && !int4_bank_mode_ && !int3_bank_mode_ && !int2_bank_mode_ && !expert_blocks_ &&
         nvfp4_fc1_b_ == nullptr && nvfp4_fc1_w_ != nullptr && nvfp4_fc2_w_ != nullptr && nvfp4_fc1_s_ != nullptr &&
         nvfp4_fc2_s_ != nullptr && stream_rows_ > 0 && resident_slots_ > 0 && !shared_primary_cache_ &&
         peer_devices_.empty() && !EffectiveHasBoundedHostCache() && !all_expert_banks_registered_ &&
         expert_slot_.size() == static_cast<size_t>(num_experts_);
}

size_t QMoEOffload::StreamLookaheadBufferBytes() const {
  // ORT_QMOE_STREAM_LOOKAHEAD_MIB caps the pinned buffer (0 disables prestaging); by default 1/32 of the physical RAM,
  // at most 1.5 GiB. A buffer smaller than a layer's non-resident set prestages the experts it holds.
  static const size_t cap_bytes = [] {
    const int64_t mib = ParseEnvironmentVariableWithDefault<int64_t>("ORT_QMOE_STREAM_LOOKAHEAD_MIB", -1);
    if (mib >= 0) return static_cast<size_t>(mib) << 20;
    uint64_t total = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX mem_stat{};
    mem_stat.dwLength = sizeof(mem_stat);
    if (GlobalMemoryStatusEx(&mem_stat)) total = mem_stat.ullTotalPhys;
#elif defined(__linux__)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) total = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
#endif
    return static_cast<size_t>(std::min<uint64_t>(uint64_t{1536} << 20, total / 32));
  }();
  // Sized from this layer's non-resident set with a tenth of headroom: the layers of a model hold about as many
  // resident experts each, and a larger set only leaves its last experts to the per-wave staging.
  size_t per_expert = 0;
  for (const size_t bytes : resident_bank_bytes_) per_expert += bytes;
  const auto cold = static_cast<size_t>(
      std::count_if(expert_slot_.begin(), expert_slot_.end(), [](int slot) { return slot < 0; }));
  const size_t bytes = (cold + cold / 10) * per_expert;
  return bytes == 0 ? 0 : std::min(cap_bytes, bytes + static_cast<size_t>(QMoEStreamLookahead::kBanks) * 256);
}

bool QMoEOffload::HasStreamLookaheadSuccessor() const {
  if (!stream_lookahead_) return false;
  const void* scope = session_controller_.get();
  std::lock_guard<std::mutex> lock(g_stream_lookahead_mutex);
  const auto it = g_stream_lookahead_layers.upper_bound({scope, layer_index_});
  if (it == g_stream_lookahead_layers.end() || it->first.first != scope) return false;
  const QMoEOffload* next = it->second;
  return next->device_id_ == device_id_ && next->StreamLookaheadEligible();
}

void QMoEOffload::PostStreamLookahead(cudaStream_t copy_stream) const {
  if (!stream_lookahead_) return;
  const void* scope = session_controller_.get();
  // Held until the job is posted, so the next node cannot be destroyed in between.
  std::lock_guard<std::mutex> lock(g_stream_lookahead_mutex);
  const auto it = g_stream_lookahead_layers.upper_bound({scope, layer_index_});
  if (it == g_stream_lookahead_layers.end() || it->first.first != scope) return;
  const QMoEOffload* next = it->second;
  if (next->device_id_ != device_id_ || !next->StreamLookaheadEligible()) return;
  QMoEStreamLookahead::Job job;
  job.owner = next;
  job.device_id = device_id_;
  job.pool_threads = (unified_cpu_service_ && cpu_threads_ > 0) ? cpu_threads_ : 0;
  job.num_experts = next->num_experts_;
  job.bank_bytes = next->resident_bank_bytes_;
  job.sources = {static_cast<const uint8_t*>(next->nvfp4_fc1_w_->DataRaw()),
                 static_cast<const uint8_t*>(next->nvfp4_fc2_w_->DataRaw()),
                 static_cast<const uint8_t*>(next->nvfp4_fc1_s_->DataRaw()),
                 static_cast<const uint8_t*>(next->nvfp4_fc2_s_->DataRaw()),
                 reinterpret_cast<const uint8_t*>(next->nvfp4_fc1_g_ ? next->nvfp4_fc1_g_->Data<float>()
                                                                     : next->default_global_scales_.data()),
                 reinterpret_cast<const uint8_t*>(next->nvfp4_fc2_g_ ? next->nvfp4_fc2_g_->Data<float>()
                                                                     : next->default_global_scales_.data())};
  for (int e = 0; e < next->num_experts_; ++e) {
    if (next->expert_slot_[static_cast<size_t>(e)] < 0) job.experts.push_back(e);
  }
  if (StreamLookaheadSelective() && stream_lookahead_->DeviceEnabled() && !next->stream_promotion_reuse_) {
    // Most routed first: the next layer then skips the rest of the job that it turns out not to need.
    std::lock_guard<std::mutex> score_lock(next->score_mutex_);
    const auto& scores = next->expert_score_;
    std::stable_sort(job.experts.begin(), job.experts.end(), [&](int32_t a, int32_t b) {
      return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
    });
  }
  const size_t staged = job.experts.size();
  if (stream_lookahead_->Post(std::move(job), copy_stream) && resident_log_) {
    std::fprintf(stderr, "QMoEOffload lookahead post layer=%lld next=%lld experts=%zu\n",
                 static_cast<long long>(layer_index_), static_cast<long long>(next->layer_index_), staged);
  }
}

void QMoEOffload::BorrowStreamLookahead(bool lend) const {
  if (!stream_lookahead_ || !stream_lookahead_->DeviceCapable()) return;
  // Without `lend`, only maps the buffer (once), keeping the mapping cost out of the first prefill that borrows it.
  if (!lend && (stream_lookahead_->DeviceMapped() || stream_lookahead_->Loaned())) return;
  if (lend && !stream_lookahead_->BeginLoan()) return;
  const auto start = std::chrono::steady_clock::now();
  const void* scope = session_controller_.get();
  // Held through the loan, so no node is destroyed while its tail is lent.
  std::lock_guard<std::mutex> lock(g_stream_lookahead_mutex);
  std::vector<const QMoEOffload*> nodes;
  for (const auto& [key, node] : g_stream_lookahead_layers) {
    if (key.first == scope && node->device_id_ == device_id_ && node->vmm_resident_slab_ &&
        !node->shared_primary_cache_) {
      nodes.push_back(node);
    }
  }
  if (!stream_lookahead_->DeviceMapped()) {
    // MapDevice takes pages from the back: lend whole tails in layer order.
    std::vector<std::vector<CUmemGenericAllocationHandle>> tails(nodes.size());
    std::vector<CUmemGenericAllocationHandle> donors;
    for (size_t i = 0; i < nodes.size(); ++i) {
      tails[i] = nodes[i]->vmm_resident_slab_->TailPageHandles();
      donors.insert(donors.end(), tails[i].begin(), tails[i].end());
    }
    std::reverse(donors.begin(), donors.end());
    const auto mapped = stream_lookahead_->MapDevice(std::move(donors));
    const std::unordered_set<CUmemGenericAllocationHandle> mapped_set(mapped.begin(), mapped.end());
    // A node's tail is aliased when any of its pages is mapped into the device buffer.
    for (size_t i = 0; i < nodes.size(); ++i) {
      for (const CUmemGenericAllocationHandle handle : tails[i]) {
        if (mapped_set.count(handle) != 0) {
          nodes[i]->elastic_tail_aliased_ = true;
          break;
        }
      }
    }
  }
  const auto mapped_at = std::chrono::steady_clock::now();
  if (!lend) {
    if (resident_log_) {
      std::fprintf(stderr, "QMoEOffload lookahead map aliased_mib=%.1f mapped_mib=%.1f ms=%.2f\n",
                   static_cast<double>(stream_lookahead_->DeviceAliasedBytes()) / (1 << 20),
                   static_cast<double>(stream_lookahead_->DeviceMappedBytes()) / (1 << 20),
                   std::chrono::duration<double, std::milli>(mapped_at - start).count());
    }
    return;
  }
  // All or nothing: a tail left in use would be overwritten by the jobs.
  bool lent = true;
  for (const QMoEOffload* node : nodes) {
    if (!node->elastic_tail_aliased_) continue;
    // The return restores the slots the node had before this loan, not its full capacity.
    node->elastic_loan_slots_ = node->physical_slots_;
    size_t freed = 0;
    const auto status = node->TryEvictElasticBytesImpl(0, node->vmm_resident_slab_->MinSlots(), freed);
    if (!status.IsOK()) {
      std::fprintf(stderr, "QMoEOffload device lookahead loan: %s\n", status.ErrorMessage().c_str());
      lent = false;
    }
  }
  const int slots = stream_lookahead_->EndLoan(lent);
  if (resident_log_) {
    const auto end = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "QMoEOffload lookahead loan borrowed_mib=%.1f mapped_mib=%.1f slots=%d/%d ms=%.2f map_ms=%.2f\n",
                 static_cast<double>(stream_lookahead_->DeviceAliasedBytes()) / (1 << 20),
                 static_cast<double>(stream_lookahead_->DeviceMappedBytes()) / (1 << 20), slots,
                 stream_lookahead_->DeviceMaxSlots(), std::chrono::duration<double, std::milli>(end - start).count(),
                 std::chrono::duration<double, std::milli>(mapped_at - start).count());
  }
}

void QMoEOffload::ReturnStreamLookahead() const {
  if (!stream_lookahead_ || !stream_lookahead_->BeginReturn()) return;
  const auto start = std::chrono::steady_clock::now();
  // By default the restored tail slots start empty and decode promotions refill them: an eager refill
  // reads ~1.2 GiB from mmapped weights (page-fault bound, ~150 ms) before the first decode token.
  const bool refill = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_LOOKAHEAD_REFILL", 0) != 0;
  const void* scope = session_controller_.get();
  int returned = 0;
  int refilled = 0;
  {
    std::lock_guard<std::mutex> lock(g_stream_lookahead_mutex);
    for (const auto& [key, node] : g_stream_lookahead_layers) {
      if (key.first != scope || !node->elastic_tail_loaned_) continue;
      node->elastic_tail_loaned_ = false;
      size_t restored = 0;
      // Without the refill, decode promotions fill the returned slots with the experts decode routes to. Without
      // resident promotions nothing would fill them, so they are refilled eagerly.
      node->elastic_restore_empty_ = !refill && node->resident_promotions_ > 0;
      if (!node->elastic_restore_empty_) ++refilled;
      const auto status = node->TryRestoreElasticBytes(restored, node->elastic_loan_slots_);
      node->elastic_restore_empty_ = false;
      if (!status.IsOK()) {
        std::fprintf(stderr, "QMoEOffload device lookahead return: %s\n", status.ErrorMessage().c_str());
      }
      ++returned;
    }
  }
  stream_lookahead_->EndReturn();
  if (resident_log_) {
    std::fprintf(stderr, "QMoEOffload lookahead return released_mib=%.1f layers=%d refilled=%d ms=%.2f\n",
                 static_cast<double>(stream_lookahead_->DeviceAliasedBytes()) / (1 << 20), returned, refilled,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  }
}

const std::vector<uint8_t>& QMoEOffload::PrefillKeepSet() const {
  std::call_once(prefill_keep_once_, [this] {
#if defined(_WIN32)
    if (!IsDirectMappedIntBank() || ranked_experts_.empty()) return;
    // MiB across all offloaded layers; -1 (default) = half of pageable RAM after reserving 13 GiB for OS, process
    // private working set, CUDA/WDDM state, and any host-pinned streamed QSA KV buffers (~8 GiB keep set on 30 GiB RAM,
    // ~25 GiB on 64 GiB RAM), leaving >=512 MiB free standby RAM for async read-ahead and decode cold experts.
    static const int64_t keep_mb = ParseEnvironmentVariableWithDefault<int64_t>("ORT_QMOE_WIN_PREFILL_KEEP_MB", -1);
    uint64_t keep_bytes = keep_mb > 0 ? static_cast<uint64_t>(keep_mb) << 20 : 0;
    if (keep_mb < 0) {
      MEMORYSTATUSEX mem_stat{};
      mem_stat.dwLength = sizeof(mem_stat);
      if (GlobalMemoryStatusEx(&mem_stat)) {
        constexpr uint64_t kSystemAndProcessHeadroom = 13ULL << 30;
        constexpr uint64_t kMinFreeStandbyHeadroom = 2ULL << 30;
        uint64_t usable_phys = mem_stat.ullTotalPhys;
        const uint64_t pinned_kv = session_controller_ ? session_controller_->StreamedHostKvBytes() : 0ULL;
        if (usable_phys > pinned_kv) {
          usable_phys -= pinned_kv;
        } else {
          usable_phys = 0;
        }
        const uint64_t total_cap =
            (usable_phys > kSystemAndProcessHeadroom) ? ((usable_phys - kSystemAndProcessHeadroom) / 2) : 0ULL;
        const uint64_t avail_cap =
            (mem_stat.ullAvailPhys > kMinFreeStandbyHeadroom)
                ? ((mem_stat.ullAvailPhys - kMinFreeStandbyHeadroom) / 2)
                : 0ULL;
        keep_bytes = std::min(total_cap, avail_cap);
      }
    }
    const size_t layers = session_controller_ ? std::max<size_t>(1, session_controller_->NumOffloadNodes()) : 1;
    const size_t expert_bytes =
        resident_bank_bytes_[0] + resident_bank_bytes_[1] + resident_bank_bytes_[2] + resident_bank_bytes_[3];
    if (keep_bytes == 0 || expert_bytes == 0) return;
    const size_t keep_count = static_cast<size_t>(keep_bytes / layers / expert_bytes);
    if (keep_count == 0) return;
    prefill_keep_.assign(static_cast<size_t>(num_experts_), 0);
    const size_t first = std::min(ranked_experts_.size(), static_cast<size_t>(std::max(0, base_resident_slots_)));
    size_t kept = 0;
    for (size_t i = first; i < ranked_experts_.size() && kept < keep_count; ++i) {
      const int expert = ranked_experts_[i];
      if (expert >= 0 && expert < num_experts_) {
        if (!expert_slot_.empty() && expert_slot_[static_cast<size_t>(expert)] >= 0) continue;
        if (!peer_expert_slot_.empty() && peer_expert_slot_[static_cast<size_t>(expert)] >= 0) continue;
        prefill_keep_[static_cast<size_t>(expert)] = 1;
        ++kept;
      }
    }
    if (resident_log_) {
      std::fprintf(stderr, "QMoEOffload prefill keep layer=%lld experts=%zu mib=%.1f\n",
                   static_cast<long long>(layer_index_), kept, static_cast<double>(kept * expert_bytes) / (1 << 20));
    }
#endif
  });
  return prefill_keep_;
}

bool QMoEOffload::IsDirectMappedIntBank() const noexcept {
  return (int4_bank_mode_ || int2_bank_mode_ || (int3_bank_mode_ && !expert_blocks_)) &&
         !(host_cache_bytes_ > 0 && file_expert_store_.IsInitialized()) && !host_complement_mode_ &&
         nvfp4_fc1_w_ && nvfp4_fc2_w_ && nvfp4_fc1_s_ && nvfp4_fc2_s_;
}

bool QMoEOffload::PostMappedNonResidentPrefetch([[maybe_unused]] uint64_t run_id) const {
#if defined(_WIN32)
  if (!IsDirectMappedIntBank()) return false;
  if (run_id != 0 && last_lookahead_run_id_.exchange(run_id, std::memory_order_relaxed) == run_id) {
    return false;
  }
  if (mapped_prefetched_once_.load(std::memory_order_relaxed)) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    // Only skip subsequent chunk lookahead on >=48 GiB RAM hosts where all expert banks remain cached in RAM;
    // on <=32 GiB RAM hosts, VirtualUnlock intentionally raises ullAvailPhys into standby while cold banks still fault.
    if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys >= (48ULL << 30) && ms.ullAvailPhys >= (4ULL << 30)) {
      return false;
    }
  }
  const uint8_t* bank_base[4] = {static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
                                 static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
                                 static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
                                 static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw())};
  MappedPrefetchRanges ranges;
  ranges.reserve(256);
  for (int expert = 0; expert < num_experts_;) {
    const bool resident_any_gpu =
        (static_cast<size_t>(expert) < expert_slot_.size() && expert_slot_[expert] >= 0) ||
        (static_cast<size_t>(expert) < peer_expert_slot_.size() && peer_expert_slot_[expert] >= 0);
    if (resident_any_gpu) {
      ++expert;
      continue;
    }
    int end_expert = expert + 1;
    while (end_expert < num_experts_ &&
           !((static_cast<size_t>(end_expert) < expert_slot_.size() && expert_slot_[end_expert] >= 0) ||
             (static_cast<size_t>(end_expert) < peer_expert_slot_.size() && peer_expert_slot_[end_expert] >= 0))) {
      ++end_expert;
    }
    const size_t span_cnt = static_cast<size_t>(end_expert - expert);
    for (int b = 0; b < 4; ++b) {
      ranges.push_back({const_cast<uint8_t*>(bank_base[b] + static_cast<size_t>(expert) * resident_bank_bytes_[b]),
                        span_cnt * resident_bank_bytes_[b]});
    }
    expert = end_expert;
  }
  mapped_prefetched_once_.store(true, std::memory_order_relaxed);
  MappedPrefetchService::Instance().Post(std::move(ranges), PrefillMemoryPriority());
  return true;
#else
  return false;
#endif
}

void QMoEOffload::ShutdownBackgroundServices() noexcept {
  if (g_live_offload_backends.load(std::memory_order_acquire) != 0) return;
  QMoESharedPeerPrefillEngine::ReleaseAll();
#if defined(_WIN32)
  MappedPrefetchService::Instance().Shutdown();
  CpuExpertPageLocker::Instance().Shutdown();
#endif
  // The doorbell worker can still create a shared pool while it starts, so it stops first.
  if (DoorbellService::Instance().Shutdown()) {
    ShutdownSharedSpinPools();
  }
}

void ShutdownQMoEBackgroundServices() noexcept {
  QMoEOffload::ShutdownBackgroundServices();
  ShutdownMoEPackedBackgroundServices();
}

void QMoEOffload::ReleasePersistentDecodePinned() const noexcept {
  if (!decode_state_ || async_in_flight_.load(std::memory_order_acquire)) {
    return;
  }
  DoorbellService::Instance().WaitForNodeIdle(this);
  if (decode_state_->doorbell_done_host && decode_state_->doorbell_req_host) {
    while (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host &&
           !async_failed_.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }
  if (aux_stream_) {
    static_cast<void>(cudaStreamSynchronize(aux_stream_));
  }
  if (promo_stream_) {
    static_cast<void>(cudaStreamSynchronize(promo_stream_));
  }
  if (decode_state_->pinned && session_controller_) {
    session_controller_->BumpGraphGeneration();
  }
  if (decode_state_->tile) {
    decode_state_->tile->host_indices = nullptr;
    decode_state_->tile->host_phases = nullptr;
    decode_state_->tile->host_input = nullptr;
    decode_state_->tile->host_result = nullptr;
  }
  if (decode_state_->doorbell_seq_dev) {
    static_cast<void>(cudaMemset(decode_state_->doorbell_seq_dev, 0, sizeof(uint64_t)));
  }
  DoorbellService::Instance().DetachNode(this);
  decode_state_->launched_seq = 0;
  decode_state_->last_promoted_seq = 0;
  decode_state_->ReleasePinned(true);
}

QMoEOffload::QMoEOffload(const OpKernelInfo& info,
                         const onnxruntime::moe_offload::MoeOffloadSessionPolicy& policy,
                         const onnxruntime::moe_offload::MoeExpertSourceDescriptor& desc,
                         const onnxruntime::moe_offload::MoeNodeExecutionPlan& plan,
                         onnxruntime::moe_offload::IMoeOffloadNode* owner_node)
    : CudaKernel(info),
      MoEBase(info, GetDeviceProp()),
      v4_planned_mode_(true),
      owner_node_(owner_node),
      v4_policy_(policy),
      v4_plan_(plan) {
  ORT_ENFORCE(!swiglu_limit_after_activation_, "QMoE offload does not support post-activation SwiGLU clipping.");
  const bool is_int3_planned = (desc.quant_type == "int" && desc.weight_bits == 3 && desc.weights_prepacked == 0);
  ORT_ENFORCE(!is_int3_planned || (!is_situ_ && routing_type_ == 0 && routed_scaling_factor_ == 1.0f),
              "INT3 QMoE offload does not support activation_type='situ' or sigmoid routing.");
  ORT_ENFORCE((routing_type_ == 0 || routing_type_ == 1) && std::isfinite(routed_scaling_factor_),
              "QMoE offload supports only softmax or sigmoid routing with finite routed_scaling_factor.");
  ORT_ENFORCE(routing_type_ == 1 || routed_scaling_factor_ == 1.0f,
              "QMoE offload softmax routing only supports routed_scaling_factor=1.0.");
  for (size_t b = 0; b < 6; ++b) {
    if (desc.banks[b].has_value() && !desc.banks[b]->external_file_path.empty()) {
      v4_bank_paths_[b] = desc.banks[b]->external_file_path.string();
      v4_bank_offsets_[b] = desc.banks[b]->external_file_offset;
    }
  }
  offload_telemetry_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_OFFLOAD_TELEMETRY", 0) == 1;
  allow_cuda_graph_ = true;
  host_complement_mode_ = false;
  ssd_cache_slots_ = 0;
  host_cache_bytes_ = static_cast<size_t>(plan.host_cache_bytes);
  swap_victim_to_host_cache_ = (host_cache_bytes_ > 0);
  ::onnxruntime::cuda::SetQMoEDeviceArenasShrunkHook(&OnQMoEDeviceArenasShrunk);
  ORT_ENFORCE(sm_ >= 80, "QMoEOffload requires SM80 or later.");

#ifdef BUILD_CUDA_EP_AS_PLUGIN
  auto input_elem_type = info.GetKernelInfo().GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
  is_bf16_ = (input_elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
#else
  int32_t input_elem_type = info.node().InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  is_bf16_ = (input_elem_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_BFLOAT16);
#endif

  session_controller_ = GetQMoESessionController();
  if (session_controller_) {
    ConfigureKvBlockStoreHostPinnedBytes(info, GetKvBlockStore().get());
    device_id_ = session_controller_->DeviceId();
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != device_id_) {
      CUDA_CALL_THROW(cudaSetDevice(device_id_));
    }
    session_controller_->RegisterOffloadNode();
    session_controller_->RegisterGraphReplayHook(
        this,
        [this](cudaStream_t s) -> common::Status { return StepBetweenRuns(s); },
        [this](cudaStream_t /*s*/, bool /*sync*/) -> common::Status {
          if (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host) {
            while (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host &&
                   !async_failed_.load(std::memory_order_acquire)) {
              std::this_thread::yield();
            }
          }
          if (decode_state_ && decode_state_->invocation_rec) {
            std::lock_guard<std::mutex> lk(decode_state_->invocation_rec->mutex);
            if (decode_state_->invocation_rec->failed) {
              return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload async CPU expert path failed: ",
                                     decode_state_->invocation_rec->error_message);
            }
          }
          if (async_failed_.load(std::memory_order_acquire)) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload async CPU expert path failed: ", async_error_message_);
          }
          return common::Status::OK();
        });
  } else {
    static_cast<void>(cudaGetDevice(&device_id_));
  }

  int4_bank_mode_ = (desc.quant_type == "int" && desc.weight_bits == 4 && desc.weights_prepacked == 1);
  int3_bank_mode_ = (desc.quant_type == "int" && desc.weight_bits == 3 && desc.weights_prepacked == 0);
  int2_bank_mode_ = (desc.quant_type == "int" && desc.weight_bits == 2 && desc.weights_prepacked == 1);
  int3_block_size_ = static_cast<int>(desc.block_size > 0 ? desc.block_size : 32);
  int2_block_size_ = static_cast<int>(desc.block_size > 0 ? desc.block_size : 64);
  mxfp4_mode_ = (desc.quant_type == "mxfp4" || desc.quant_type == "fp4");
  nvfp4_mode_ = (desc.quant_type == "nvfp4") || mxfp4_mode_ || int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_;
  doorbell_enabled_ = plan.enable_hybrid_cpu_decode && nvfp4_mode_ &&
                      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_DOORBELL", 1) == 1;
  overlap_shared_expert_ = true;
  fuse_merge_finalize_ = true;
#ifdef BUILD_CUDA_EP_AS_PLUGIN
  if (info.GetKernelInfo().GetOutputCount() > 0) {
    const auto kinfo = info.GetKernelInfo();
    const size_t n_inputs = kinfo.GetInputCount();
    std::vector<std::string> input_names;
    input_names.reserve(n_inputs);
    for (size_t i = 0; i < n_inputs; ++i) {
      input_names.push_back(kinfo.GetInputName(i));
    }
    output0_name_ = onnxruntime::cuda::MoeSharedExpertBridge::MakeRoutedOutputKey(
        nullptr, kinfo.GetOperatorType(), kinfo.GetNodeName(), input_names, kinfo.GetOutputName(0));
  }
#else
  if (!info.node().OutputDefs().empty() && info.node().OutputDefs()[0] != nullptr &&
      info.node().OutputDefs()[0]->Exists()) {
    std::vector<std::string> input_names;
    input_names.reserve(info.node().InputDefs().size());
    for (const NodeArg* inp : info.node().InputDefs()) {
      input_names.push_back((inp != nullptr && inp->Exists()) ? inp->Name() : std::string{});
    }
    output0_name_ = onnxruntime::cuda::MoeSharedExpertBridge::MakeRoutedOutputKey(
        static_cast<const void*>(&info.node()), info.node().OpType(), info.node().Name(), input_names,
        info.node().OutputDefs()[0]->Name());
  }
#endif

  ORT_ENFORCE(nvfp4_mode_, "QMoEOffload v4 planned backend currently requires quant_type in {'nvfp4', 'fp4', 'int'}.");
  InitializeNvfp4Offload(info);
}

QMoEOffload::QMoEOffload(const OpKernelInfo& info)
    : CudaKernel(info), MoEBase(info, GetDeviceProp()) {
  ORT_ENFORCE(!swiglu_limit_after_activation_, "QMoE offload does not support post-activation SwiGLU clipping.");
  const std::string init_quant_type = info.GetAttrOrDefault<std::string>("quant_type", "int");
  const bool init_nvfp4_or_mxfp4 = (init_quant_type == "nvfp4" || init_quant_type == "mxfp4" || init_quant_type == "fp4");
  ORT_ENFORCE(init_nvfp4_or_mxfp4 || (!is_situ_ && routing_type_ == 0 && routed_scaling_factor_ == 1.0f),
              "Legacy INT4 QMoEOffload does not support activation_type='situ' or sigmoid routing.");
  ORT_ENFORCE((routing_type_ == 0 || routing_type_ == 1) && std::isfinite(routed_scaling_factor_),
              "QMoEOffload supports only softmax or sigmoid routing with finite routed_scaling_factor.");
  ORT_ENFORCE(routing_type_ == 1 || routed_scaling_factor_ == 1.0f,
              "QMoEOffload softmax routing only supports routed_scaling_factor=1.0.");
  ::onnxruntime::cuda::SetQMoEDeviceArenasShrunkHook(&OnQMoEDeviceArenasShrunk);
  staging_optimization_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_OFFLOAD_STAGING_OPT", 0);
  ORT_ENFORCE(staging_optimization_ >= 0 && staging_optimization_ <= 3,
              "ORT_QMOE_OFFLOAD_STAGING_OPT must be 0..3 (tiled scales=1, combined upload=2).");
  allow_cuda_graph_ =
      (info.GetAttrOrDefault<int64_t>("allow_cuda_graph", 0) == 1) ||
      (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_ALLOW_CUDA_GRAPH", 0) == 1);
  host_complement_mode_ =
      (info.GetAttrOrDefault<int64_t>("host_complement_mode", 0) == 1) ||
      (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_HOST_COMPLEMENT_MODE", 0) == 1);
  ssd_cache_slots_ = std::max(
      static_cast<int>(info.GetAttrOrDefault<int64_t>("ssd_cache_slots", 0)),
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SSD_CACHE_SLOTS", 0));
  const int host_cache_mib = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_HOST_CACHE_MIB", 0);
  ORT_ENFORCE(host_cache_mib >= 0, "ORT_QMOE_HOST_CACHE_MIB must be nonnegative.");
  if (host_cache_mib > 0) {
    const int layers = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_HOST_CACHE_LAYERS", 0);
    ORT_ENFORCE(layers > 0 && info.GetAttrOrDefault<int64_t>("layer_index", -1) >= 0 &&
                    info.GetAttrOrDefault<int64_t>("layer_index", -1) < layers,
                "Bounded host cache requires ORT_QMOE_HOST_CACHE_LAYERS and a valid layer_index.");
    ORT_ENFORCE(!host_complement_mode_ && ssd_cache_slots_ == 0 &&
                    ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_PIN_EXPERTS", 0) == 0 &&
                    ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_ROWS", 0) == 0,
                "Bounded host cache cannot be combined with complement, legacy SSD, whole-expert pinning, or shared streaming.");
    swap_victim_to_host_cache_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_HOST_CACHE_VICTIM_SWAP", 1) != 0;
    host_cache_bytes_ = (SafeInt<size_t>(host_cache_mib) * (size_t{1} << 20)) / layers;
    ORT_ENFORCE(host_cache_bytes_ > 0, "Host cache budget is too small for the configured layer count.");
  }
  ssd_store_path_ = info.GetAttrOrDefault<std::string>("ssd_store_path", "");
  if (ssd_store_path_.empty()) {
    if (const char* env_path = std::getenv("ORT_QMOE_SSD_STORE_PATH")) {
      ssd_store_path_ = env_path;
    }
  }
  if (!allow_cuda_graph_) {
    const auto& options = info.GetConfigOptions();
    for (const auto* key : {"ep.cuda.enable_cuda_graph", "ep.CUDAExecutionProvider.enable_cuda_graph", "enable_cuda_graph"}) {
      const auto graph = options.GetConfigEntry(key);
      ORT_ENFORCE(!graph.has_value() || *graph == "0" || *graph == "false",
                  "QMoEOffload requires CUDA graphs off; enabled graph option ", key, ".");
    }
#ifndef BUILD_CUDA_EP_AS_PLUGIN
    ORT_ENFORCE(!info.GetExecutionProvider()->IsGraphCaptureEnabled(),
                "QMoEOffload requires CUDA graphs off; eager streaming cannot be captured.");
#endif
  }
  ORT_ENFORCE(sm_ >= 80, "QMoEOffload requires CUDA SM80 or later.");

#ifdef BUILD_CUDA_EP_AS_PLUGIN
  auto input_elem_type = info.GetKernelInfo().GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
  is_bf16_ = (input_elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
#else
  int32_t input_elem_type = info.node().InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  is_bf16_ = (input_elem_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_BFLOAT16);
#endif

  session_controller_ = GetQMoESessionController();
  if (session_controller_) {
    ConfigureKvBlockStoreHostPinnedBytes(info, GetKvBlockStore().get());
    device_id_ = session_controller_->DeviceId();
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != device_id_) {
      CUDA_CALL_THROW(cudaSetDevice(device_id_));
    }
    session_controller_->RegisterOffloadNode();
    session_controller_->RegisterGraphReplayHook(
        this,
        [this](cudaStream_t s) -> common::Status { return StepBetweenRuns(s); },
        [this](cudaStream_t /*s*/, bool /*sync*/) -> common::Status {
          if (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host) {
            while (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host &&
                   !async_failed_.load(std::memory_order_acquire)) {
              std::this_thread::yield();
            }
          }
          if (decode_state_ && decode_state_->invocation_rec) {
            std::lock_guard<std::mutex> lk(decode_state_->invocation_rec->mutex);
            if (decode_state_->invocation_rec->failed) {
              return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload async CPU expert path failed: ",
                                     decode_state_->invocation_rec->error_message);
            }
          }
          if (async_failed_.load(std::memory_order_acquire)) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload async CPU expert path failed: ", async_error_message_);
          }
          return common::Status::OK();
        });
  } else {
    static_cast<void>(cudaGetDevice(&device_id_));
  }

  const std::string quant_type = info.GetAttrOrDefault<std::string>("quant_type", "int");
  ORT_ENFORCE(quant_type == "int" || quant_type == "nvfp4" || quant_type == "mxfp4" || quant_type == "fp4",
              "QMoEOffload supports quant_type='int', 'nvfp4', or 'mxfp4' ('fp4'), got '", quant_type, "'.");
  mxfp4_mode_ = (quant_type == "mxfp4" || quant_type == "fp4");
  nvfp4_mode_ = (quant_type == "nvfp4") || mxfp4_mode_;
  doorbell_enabled_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_DOORBELL", nvfp4_mode_ ? 1 : 0) == 1;
  overlap_shared_expert_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_OVERLAP_SHARED_EXPERT", 1) == 1;
  fuse_merge_finalize_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_FUSE_MERGE_FINALIZE", 1) == 1;
#ifdef BUILD_CUDA_EP_AS_PLUGIN
  if (info.GetKernelInfo().GetOutputCount() > 0) {
    const auto kinfo = info.GetKernelInfo();
    const size_t n_inputs = kinfo.GetInputCount();
    std::vector<std::string> input_names;
    input_names.reserve(n_inputs);
    for (size_t i = 0; i < n_inputs; ++i) {
      input_names.push_back(kinfo.GetInputName(i));
    }
    output0_name_ = onnxruntime::cuda::MoeSharedExpertBridge::MakeRoutedOutputKey(
        nullptr, kinfo.GetOperatorType(), kinfo.GetNodeName(), input_names, kinfo.GetOutputName(0));
  }
#else
  if (!info.node().OutputDefs().empty() && info.node().OutputDefs()[0] != nullptr &&
      info.node().OutputDefs()[0]->Exists()) {
    std::vector<std::string> input_names;
    input_names.reserve(info.node().InputDefs().size());
    for (const NodeArg* inp : info.node().InputDefs()) {
      input_names.push_back((inp != nullptr && inp->Exists()) ? inp->Name() : std::string{});
    }
    output0_name_ = onnxruntime::cuda::MoeSharedExpertBridge::MakeRoutedOutputKey(
        static_cast<const void*>(&info.node()), info.node().OpType(), info.node().Name(), input_names,
        info.node().OutputDefs()[0]->Name());
  }
#endif

  ORT_ENFORCE(info.GetAttrOrDefault<int64_t>("expert_weight_bits", 4) == 4,
              "QMoEOffload requires expert_weight_bits=4.");
  for (const auto* attribute : {"fc1_expert_weight_bits", "fc2_expert_weight_bits", "fc3_expert_weight_bits"}) {
    ORT_ENFORCE(info.GetAttrOrDefault<int64_t>(attribute, 4) == 4,
                "QMoEOffload does not support mixed expert weight widths.");
  }

  ORT_ENFORCE(activation_type_ == ck::ActivationType::Swiglu &&
                  (nvfp4_mode_ ? (swiglu_fusion_ == 0 || swiglu_fusion_ == 1) : (swiglu_fusion_ == 1)) &&
                  !use_sparse_mixer_,
              "QMoEOffload requires fused interleaved SwiGLU/SITU and use_sparse_mixer=0.");
  const auto normalize = info.GetAttrOrDefault<int64_t>("normalize_routing_weights", 0);
  ORT_ENFORCE((normalize == 0 || normalize == 1) &&
                  info.GetAttrOrDefault<int64_t>("use_sparse_mixer", 0) == 0 &&
                  info.GetAttrOrDefault<int64_t>("accuracy_level", 0) == 0,
              "QMoEOffload does not support sparse mixer or CPU accuracy modes.");
  ORT_ENFORCE(std::isfinite(activation_alpha_) && std::isfinite(activation_beta_) &&
                  !std::isnan(swiglu_limit_) && swiglu_limit_ >= 0,
              "QMoEOffload has invalid SwiGLU parameters.");

  if (nvfp4_mode_) {
    InitializeNvfp4Offload(info);
    return;
  }

  ORT_ENFORCE(!is_bf16_, "QMoEOffload quant_type='int' requires FP16 activations.");
  ORT_ENFORCE(block_size_ == 32, "QMoEOffload symmetric INT4 requires block_size=32.");
  const auto prepacked = info.GetAttrOrDefault<int64_t>("weights_prepacked", -1);
  ORT_ENFORCE((prepacked == -1 || prepacked == 1) &&
                  info.GetAttrOrDefault<std::string>("packing_layout", "cutlass_sm80_int4_v1") ==
                      "cutlass_sm80_int4_v1",
              "QMoEOffload requires immutable cutlass_sm80_int4_v1 prepacked weights; raw layouts are unsupported.");

  const bool legacy_shared = InputExists(info, 21);
  const bool compact_shared = !legacy_shared && info.GetAttrOrDefault<int64_t>("layout_version", -1) == 1 &&
                              InputExists(info, 2) && !InputExists(info, 5) && !InputExists(info, 6);
  shared_mode_ = legacy_shared || compact_shared;
  v3_compact_shared_ = compact_shared;
  if (shared_mode_) {
    InitializeShared(info);
    return;
  }

  ORT_ENFORCE(info.GetAttrOrDefault<int64_t>("layout_version", -1) == -1,
              "QMoEOffload layout_version requires shared expert_blocks.");
  for (int index = 22; index <= 25; ++index) {
    ORT_ENFORCE(!InputExists(info, index), "QMoEOffload shared inputs require expert_blocks.");
  }
  ORT_ENFORCE(info.GetAttrOrDefault<int64_t>("expert_cache_bytes", 0) == 0,
              "QMoEOffload eager streaming supports expert_cache_bytes=0 only; persistent cache is not implemented.");
  for (int index : {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}) {
    ORT_ENFORCE(!InputExists(info, index),
                "QMoEOffload does not support FC3, zero points, separate router weights or FP quantization inputs; slot ",
                index, " is present.");
  }

  constexpr std::array<int, 4> bank_slots{2, 5, 3, 6};
  for (size_t bank = 0; bank < bank_slots.size(); ++bank) {
    ORT_ENFORCE(Info().TryGetConstantInput(bank_slots[bank], &banks_[bank]) && banks_[bank] != nullptr,
                "QMoEOffload bank and scale inputs must be immutable CPU initializers; missing slot ", bank_slots[bank], ".");
    const auto& location = banks_[bank]->Location().device;
    ORT_ENFORCE(location.Type() == OrtDevice::CPU && location.MemType() == OrtDevice::MemType::DEFAULT,
                "QMoEOffload bank and scale inputs must use pageable CPU memory.");
    ORT_ENFORCE(banks_[bank]->Shape().NumDimensions() == 3 && banks_[bank]->DataRaw() != nullptr,
                "QMoEOffload banks and scales must be nonempty contiguous rank-three tensors.");
    ORT_ENFORCE(bank < 2 ? banks_[bank]->IsDataType<uint8_t>() : banks_[bank]->IsDataType<MLFloat16>(),
                "QMoEOffload requires uint8 packed banks and FP16 scales.");
  }
  const auto& fc1 = banks_[0]->Shape();
  const auto& fc2 = banks_[1]->Shape();
  ORT_ENFORCE(fc1[0] >= 2 && fc1[0] <= std::numeric_limits<int>::max() &&
                  fc1[1] > 0 && fc1[1] <= std::numeric_limits<int>::max() &&
                  fc2[1] > 0 && fc2[1] <= std::numeric_limits<int>::max() / 2,
              "QMoEOffload expert/feature dimensions are invalid or exceed the runner's integer limits.");
  num_experts_ = static_cast<int>(fc1[0]);
  hidden_size_ = static_cast<int>(fc1[1]);
  inter_size_ = static_cast<int>(fc2[1]);
  ORT_ENFORCE(hidden_size_ % 64 == 0 && inter_size_ % 64 == 0 && fc1[2] == inter_size_ &&
                  fc2[0] == num_experts_ && fc2[2] == hidden_size_ / 2,
              "QMoEOffload requires SM80 packed FC1 [E,H,I] and FC2 [E,I,H/2], with H and I multiples of 64.");
  const auto& scales1 = banks_[2]->Shape();
  const auto& scales2 = banks_[3]->Shape();
  ORT_ENFORCE(scales1[0] == num_experts_ && scales1[1] == int64_t{2} * inter_size_ &&
                  scales1[2] == hidden_size_ / 32 && scales2[0] == num_experts_ &&
                  scales2[1] == hidden_size_ && scales2[2] == inter_size_ / 32,
              "QMoEOffload requires FP16 scales [E,2I,H/32] and [E,H,I/32].");
  for (size_t bias = 0; bias < 2; ++bias) {
    const int slot = bias == 0 ? 4 : 7;
    if (!InputExists(info, slot)) continue;
    const size_t bank = 4 + bias;
    ORT_ENFORCE(Info().TryGetConstantInput(slot, &banks_[bank]) && banks_[bank] != nullptr &&
                    banks_[bank]->IsDataType<MLFloat16>() && banks_[bank]->Shape().NumDimensions() == 2 &&
                    banks_[bank]->Shape()[0] == num_experts_ &&
                    banks_[bank]->Shape()[1] == (bias == 0 ? int64_t{2} * inter_size_ : hidden_size_) &&
                    banks_[bank]->Location().device.Type() == OrtDevice::CPU &&
                    banks_[bank]->Location().device.MemType() == OrtDevice::MemType::DEFAULT,
                "QMoEOffload bias inputs must be immutable pageable CPU FP16 [E,2I] or [E,H] tensors.");
  }
  for (size_t bank = 2; bank < banks_.size(); ++bank) {
    if (!banks_[bank]) continue;
    ORT_ENFORCE(banks_[bank]->DataRaw() != nullptr &&
                    reinterpret_cast<uintptr_t>(banks_[bank]->DataRaw()) % alignof(MLFloat16) == 0,
                "QMoEOffload FP16 CPU scales and biases require non-null naturally aligned storage.");
  }
  ORT_ENFORCE(k_ > 0 && k_ <= num_experts_, "QMoEOffload k must be in [1,E].");
  ORT_ENFORCE(!onnxruntime::llm::kernels::moe_gemv::is_moe_gemv_fused_finalize_supported(
                  sm_, 1, k_, k_, hidden_size_, inter_size_, 4, 32),
              "QMoEOffload requires the resident grouped FC2 FP16 contribution contract; "
              "decode shapes using fused FP32 GEMV finalization are unsupported. Use k >= ",
              kGroupedMoeMinRows, ".");

  const auto tile = info.GetAttrOrDefault<int64_t>("token_tile_size", 32);
  const auto wave = info.GetAttrOrDefault<int64_t>("expert_wave_size", 1);
  const auto gpu_limit = info.GetAttrOrDefault<int64_t>("gpu_working_bytes", int64_t{64} << 20);
  const auto pinned_limit = info.GetAttrOrDefault<int64_t>("pinned_staging_bytes", int64_t{8} << 20);
  ORT_ENFORCE(tile > 0 && tile <= std::numeric_limits<int>::max() && wave > 0 && wave < num_experts_ &&
                  gpu_limit > 0 && pinned_limit > 0,
              "QMoEOffload needs positive tile/byte limits and expert_wave_size in [1,E-1]; full-bank staging is forbidden.");
  token_tile_size_ = static_cast<int>(tile);
  expert_wave_size_ = static_cast<int>(wave);
  max_routes_ = SafeInt<int>(tile) * k_;
  max_wave_routes_ = std::max(kGroupedMoeMinRows, static_cast<int>(SafeInt<int>(tile) * std::min(k_, wave)));
  ORT_ENFORCE(SafeInt<int64_t>(tile) * num_experts_ <= std::numeric_limits<int>::max() &&
                  SafeInt<int64_t>(max_wave_routes_) * expert_wave_size_ <= std::numeric_limits<int>::max(),
              "QMoEOffload tile routing exceeds the runner's integer indexing limits.");

  expert_bytes_[0] = SafeInt<size_t>(hidden_size_) * inter_size_;
  expert_bytes_[1] = SafeInt<size_t>(inter_size_) * hidden_size_ / 2;
  expert_bytes_[2] = SafeInt<size_t>(2) * inter_size_ * (hidden_size_ / 32) * sizeof(MLFloat16);
  expert_bytes_[3] = SafeInt<size_t>(hidden_size_) * (inter_size_ / 32) * sizeof(MLFloat16);
  expert_bytes_[4] = banks_[4] ? static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(MLFloat16)) : size_t{0};
  expert_bytes_[5] = banks_[5] ? static_cast<size_t>(SafeInt<size_t>(hidden_size_) * sizeof(MLFloat16)) : size_t{0};
  size_t staging_bytes = 0;
  for (size_t bank = 0; bank < banks_.size(); ++bank) {
    ORT_ENFORCE(!banks_[bank] || SafeInt<size_t>(expert_bytes_[bank]) * num_experts_ == banks_[bank]->SizeInBytes(),
                "QMoEOffload bank byte extent is inconsistent with its packed layout.");
    const size_t bytes = SafeInt<size_t>(expert_bytes_[bank]) * expert_wave_size_;
    staging_offsets_[bank] = AddSlab(bytes, staging_bytes);
    offsets_[bank] = AddSlab(bytes, scratch_bytes_);
  }
  expert_slab_bytes_ = scratch_bytes_;
  ORT_ENFORCE(staging_bytes == expert_slab_bytes_, "QMoEOffload CPU and CUDA bank slab layouts differ.");
  const int max_metadata_routes = std::max(max_routes_, kGroupedMoeMinRows);
  const size_t route_bytes = SafeInt<size_t>(max_metadata_routes) * sizeof(int);
  host_indices_offset_ = AddSlab(route_bytes, staging_bytes);
  host_routes_offset_ = AddSlab(route_bytes, staging_bytes);
  host_compact_offset_ = AddSlab(route_bytes, staging_bytes);
  ORT_ENFORCE(staging_bytes <= SafeInt<size_t>(pinned_limit),
              "QMoEOffload pinned ring requires ", staging_bytes, " bytes, exceeding pinned_staging_bytes=", pinned_limit, ".");
  ORT_ENFORCE(scratch_bytes_ <= SafeInt<size_t>(gpu_limit),
              "QMoEOffload expert wave alone requires ", scratch_bytes_, " bytes, exceeding gpu_working_bytes=", gpu_limit, ".");

  runner_ = std::make_unique<ck::CutlassMoeFCRunner<half, cutlass::uint4b_t>>(
      sm_, activation_type_, false, false);
  ORT_ENFORCE(!runner_->getTactics().empty(), "QMoEOffload has no compatible SM80 INT4 GEMM tactic.");
  const ck::MOEParallelismConfig parallelism;
  for (int experts = 1; experts <= expert_wave_size_; ++experts) {
    const int route_bound = std::max(kGroupedMoeMinRows,
                                     static_cast<int>(SafeInt<int>(token_tile_size_) * std::min<int64_t>(k_, experts)));
    for (int rows = kGroupedMoeMinRows; rows <= route_bound; ++rows) {
      workspace_bytes_ = std::max(workspace_bytes_, runner_->getWorkspaceSize(
                                                        rows, hidden_size_, inter_size_, experts, 1, activation_type_, parallelism, true, swiglu_fusion_));
    }
  }
  offsets_[RouterScales] = AddSlab(SafeInt<size_t>(max_routes_) * sizeof(float), scratch_bytes_);
  offsets_[RouterIndices] = AddSlab(route_bytes, scratch_bytes_);
  offsets_[UnitScales] = AddSlab(SafeInt<size_t>(max_metadata_routes) * sizeof(float), scratch_bytes_);
  offsets_[IdentityPermutation] = AddSlab(route_bytes, scratch_bytes_);
  offsets_[RouteIds] = AddSlab(route_bytes, scratch_bytes_);
  offsets_[CompactExperts] = AddSlab(route_bytes, scratch_bytes_);
  offsets_[WavePermutation] = AddSlab(route_bytes, scratch_bytes_);
  const size_t wave_activation_bytes = SafeInt<size_t>(max_wave_routes_) * hidden_size_ * sizeof(half);
  offsets_[GatheredInput] = AddSlab(wave_activation_bytes, scratch_bytes_);
  offsets_[WaveOutput] = AddSlab(wave_activation_bytes, scratch_bytes_);
  offsets_[Contributions] = AddSlab(SafeInt<size_t>(max_routes_) * hidden_size_ * sizeof(half), scratch_bytes_);
  offsets_[RouteBias] = AddSlab(banks_[5] ? static_cast<size_t>(SafeInt<size_t>(max_routes_) * hidden_size_ * sizeof(half)) : size_t{0},
                                scratch_bytes_);
  offsets_[RunnerWorkspace] = AddSlab(workspace_bytes_, scratch_bytes_);
  ORT_ENFORCE(scratch_bytes_ <= SafeInt<size_t>(gpu_limit),
              "QMoEOffload needs ", scratch_bytes_, " GPU scratch bytes (expert wave, route slabs, activations and ",
              workspace_bytes_, " runner workspace), exceeding gpu_working_bytes=", gpu_limit, ".");

  expert_to_slot_.reserve(num_experts_);
  for (int expert = 0; expert < num_experts_; ++expert) expert_to_slot_.emplace_back(-1);
  wave_experts_.reserve(expert_wave_size_);
  for (int expert = 0; expert < expert_wave_size_; ++expert) wave_experts_.emplace_back(0);
  pinned_ring_ = AllocateBufferOnCPUPinned<uint8_t>(staging_bytes);
  ORT_ENFORCE(pinned_ring_ != nullptr, "QMoEOffload failed to allocate its bounded pinned staging ring.");
  if (staging_optimization_ & 2) std::memset(pinned_ring_.get(), 0, expert_slab_bytes_);
}

QMoEOffload::~QMoEOffload() {
  {
    std::lock_guard<std::mutex> lock(g_mapped_layers_mutex);
    for (auto it = g_mapped_layers.begin(); it != g_mapped_layers.end();) {
      it = (it->second == this) ? g_mapped_layers.erase(it) : std::next(it);
    }
  }
  {
    std::lock_guard<std::mutex> lock(g_stream_lookahead_mutex);
    for (auto it = g_stream_lookahead_layers.begin(); it != g_stream_lookahead_layers.end();) {
      it = (it->second == this) ? g_stream_lookahead_layers.erase(it) : std::next(it);
    }
  }
  // No job can be posted for this node any more; stop one that reads its banks.
  if (stream_lookahead_) stream_lookahead_->Cancel(this);
#if defined(_WIN32)
  if (!cpu_locked_experts_.empty()) {
    // The banks' mapping releases the locked pages; only the queued work and the process accounting remain.
    CpuExpertPageLocker::Instance().Cancel(this);
    std::lock_guard<std::mutex> lock(g_cpu_expert_lock_mutex);
    g_cpu_expert_locked_bytes -= std::min(g_cpu_expert_locked_bytes, cpu_locked_bytes_);
  }
#endif
  int prev_dev = -1;
  const bool restore_dev = (device_id_ >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_);
  if (restore_dev) {
    static_cast<void>(cudaSetDevice(device_id_));
  }
  if (session_controller_) {
    session_controller_->UnregisterOffloadNode(this);
  }
  if (nvfp4_mode_ && nvfp4_fc1_w_) {
    UnregisterQMoEDenseLayerHostWeights(
        device_id_, layer_index_, static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()));
  }
  // 4-step teardown order (v3 Section 7.7 / F10):
  // 1) Drain participating main, auxiliary, promotion, prefill DMA, and landing copy streams
  //    while CPU expert service remains active.
  //    Wait with failed-context guard so a dead CUDA context that skipped host callbacks never hangs.
  bool context_failed = false;
  if (final_device_done_ != nullptr && final_device_done_recorded_.load(std::memory_order_acquire)) {
    const cudaError_t sync_err = cudaEventSynchronize(final_device_done_);
    if (IsStickyCudaContextError(sync_err)) context_failed = true;
  }
  if (aux_stream_) {
    const cudaError_t sync_err = cudaStreamSynchronize(aux_stream_);
    if (sync_err != cudaSuccess) {
      async_in_flight_.store(false, std::memory_order_release);
      async_failed_.store(true, std::memory_order_release);
      if (IsStickyCudaContextError(sync_err)) context_failed = true;
    }
  }
  if (promo_stream_) {
    const cudaError_t sync_err = cudaStreamSynchronize(promo_stream_);
    if (IsStickyCudaContextError(sync_err)) context_failed = true;
  }
  if (nvfp4_mode_) {
    auto& dma_state = DevicePrefillDmaState::ForDevice(device_id_);
    std::lock_guard<std::mutex> dma_lock(dma_state.mutex);
    if (dma_state.dma_stream) {
      const cudaError_t sync_err = cudaStreamSynchronize(dma_state.dma_stream);
      if (IsStickyCudaContextError(sync_err)) context_failed = true;
    }
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (async_in_flight_.load(std::memory_order_acquire)) {
    const cudaError_t peek_err = cudaPeekAtLastError();
    if (IsStickyCudaContextError(peek_err) || std::chrono::steady_clock::now() > deadline) {
      if (IsStickyCudaContextError(peek_err)) context_failed = true;
      break;
    }
    std::this_thread::yield();
  }
  if (stream_shared_) {
    std::lock_guard<std::mutex> lock(stream_shared_->mutex);
    if (stream_shared_->copy_stream) {
      const cudaError_t sync_err = cudaStreamSynchronize(stream_shared_->copy_stream);
      if (IsStickyCudaContextError(sync_err)) context_failed = true;
    }
  }
  // 2) Stop doorbell and SSD background services for this node after all device streams have drained.
  if (decode_state_ && decode_state_->registered_with_doorbell) {
    DoorbellService::Instance().UnregisterNode(this);
    decode_state_->registered_with_doorbell = false;
  }
  if (offload_telemetry_ && decode_state_ && decode_state_->telemetry && !context_failed) {
    QMoEOffloadTelemetry telemetry{};
    if (cudaMemcpy(&telemetry, decode_state_->telemetry, sizeof(telemetry), cudaMemcpyDeviceToHost) == cudaSuccess) {
      uint64_t substitutions = 0;
      uint64_t conversions = 0;
      for (int row = 0; row < kQMoETailSubstitutionMaxRows; ++row) {
        substitutions += telemetry.substituted_routes_count[row];
        conversions += telemetry.zero_cold_conversions_count[row];
      }
      // Emit the whole record with one write so concurrent session teardown cannot interleave partial JSON.
      char head[768];
      const int head_len = std::snprintf(
          head, sizeof(head),
          "QMoEOffload telemetry {\"layer\":%" PRId64 ",\"layer_calls\":%" PRIu64
          ",\"zero_cold_short_circuits\":%" PRIu64 ",\"cpu_doorbell_wakeups\":%" PRIu64
          ",\"cold_routes\":%" PRIu64 ",\"substituted_routes_count\":%" PRIu64
          ",\"zero_cold_conversions_count\":%" PRIu64
          ",\"last_cold_count\":%d,\"launched_seq\":%" PRIu64 ",\"request_seq\":%" PRIu64 ",\"done_seq\":%" PRIu64
          ",\"last_serviced_seq\":%" PRIu64 ",\"last_promoted_seq\":%" PRIu64 ",\"last_indices\":[",
          static_cast<int64_t>(layer_index_), static_cast<uint64_t>(telemetry.layer_calls),
          static_cast<uint64_t>(telemetry.zero_cold_short_circuits),
          static_cast<uint64_t>(decode_state_->cpu_doorbell_wakeups),
          static_cast<uint64_t>(telemetry.cold_routes),
          static_cast<uint64_t>(substitutions), static_cast<uint64_t>(conversions),
          telemetry.last_cold_count, static_cast<uint64_t>(decode_state_->launched_seq),
          static_cast<uint64_t>(decode_state_->doorbell_req_host ? *decode_state_->doorbell_req_host : 0),
          static_cast<uint64_t>(decode_state_->doorbell_done_host ? *decode_state_->doorbell_done_host : 0),
          static_cast<uint64_t>(decode_state_->last_serviced_seq),
          static_cast<uint64_t>(decode_state_->last_promoted_seq));
      std::string record(head, head_len > 0 ? std::min<size_t>(static_cast<size_t>(head_len), sizeof(head) - 1) : 0);
      const int logged_routes = std::clamp(telemetry.last_route_count, 0, 256);
      for (int route = 0; route < logged_routes; ++route) {
        record += (route == 0 ? "" : ",");
        record += std::to_string(telemetry.last_indices[route]);
      }
      record += "],\"last_weights\":[";
      for (int route = 0; route < logged_routes; ++route) {
        char weight[32];
        std::snprintf(weight, sizeof(weight), "%.9g", telemetry.last_weights[route]);
        record += (route == 0 ? "" : ",");
        record += weight;
      }
      record += "]}\n";
      std::fwrite(record.data(), 1, record.size(), stderr);
      std::fflush(stderr);
    }
  }
  const uint64_t ssd_hits = file_expert_store_.CacheHits();
  const uint64_t ssd_pf_hits = file_expert_store_.PrefetchHits();
  const uint64_t ssd_misses = file_expert_store_.SsdMisses();
  const uint64_t ssd_read_ns = file_expert_store_.ReadNanoseconds();
  const uint64_t ssd_read_bytes = file_expert_store_.BytesReadFromSsd();
  if (callback_timing_ && callback_timing_->SelectedCalls() > 0 && callback_timing_->Quiescent()) {
    try {
      callback_timing_->Persist();
    } catch (...) {
    }
  }
  if (owned_layer_cache_) {
    std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
    owned_layer_cache_->owner = nullptr;
    owned_layer_cache_->slab_ptr = nullptr;
    owned_layer_cache_->slot_table_dev_ptr = nullptr;
    owned_layer_cache_->expert_slot_ptr = nullptr;
    owned_layer_cache_->file_store_ptr = nullptr;
  }
  // If a sticky CUDA context error occurred and device quiescence cannot be guaranteed,
  // quarantine device allocations and registered host ranges rather than calling cudaHostUnregister/cudaFree
  // while DMA state is indeterminate (v3 Section 7.7 / F10).
  if (context_failed) {
    static_cast<void>(resident_slab_.release());
    static_cast<void>(resident_fc1_bias_slab_.release());
    static_cast<void>(stream_fc1_bias_slab_[0].release());
    static_cast<void>(stream_fc1_bias_slab_[1].release());
    static_cast<void>(slot_table_dev_.release());
    static_cast<void>(fc2_bias_gpu_.release());
    static_cast<void>(complement_host_slab_.release());
    for (auto& buf : staged_scale_buffers_) {
      static_cast<void>(buf.release());
    }
    staged_scale_buffers_.clear();
    if (decode_state_) {
      static_cast<void>(decode_state_->scratch.release());
      decode_state_->ReleasePinned(false);
    }
    if (experts_registered_) {
      auto pinned_budget = GetCudaHostPinnedMemoryBudget();
      for (const void* ptr : registered_host_ptrs_) {
        if (ptr && pinned_budget) pinned_budget->QuarantineHostRange(ptr);
      }
      registered_host_ptrs_.clear();
    }
  } else {
    for (auto& buf : staged_scale_buffers_) {
      if (buf && buf->done_event) {
        static_cast<void>(cudaEventDestroy(buf->done_event));
        buf->done_event = nullptr;
      }
    }
    staged_scale_buffers_.clear();
    if (final_device_done_) cudaEventDestroy(final_device_done_);
    if (slot_reader_done_) cudaEventDestroy(slot_reader_done_);
    if (join_event_) cudaEventDestroy(join_event_);
    if (fork_event_) cudaEventDestroy(fork_event_);
    if (aux_stream_) cudaStreamDestroy(aux_stream_);
    if (promo_ready_) cudaEventDestroy(promo_ready_);
    if (promo_stream_) cudaStreamDestroy(promo_stream_);
    if (decode_state_) {
      decode_state_->ReleasePinned(true);
    }
    // 4) Unregister pinned host ranges only after all DMA and CPU readers have finished (F08).
    if (experts_registered_) {
      auto pinned_budget = GetCudaHostPinnedMemoryBudget();
      for (const void* ptr : registered_host_ptrs_) {
        if (!ptr) continue;
        size_t reg_bytes = 0;
        if (!pinned_budget) {
          static_cast<void>(cudaHostUnregister(const_cast<void*>(ptr)));
        } else if (pinned_budget->ReleaseHostRangeOwner(ptr, &reg_bytes)) {
          const bool unreg_ok = (cudaHostUnregister(const_cast<void*>(ptr)) == cudaSuccess);
          if (!unreg_ok) static_cast<void>(cudaGetLastError());
          pinned_budget->FinishUnregisterHostRange(reg_bytes, unreg_ok);
        }
      }
      registered_host_ptrs_.clear();
    }
  }
  if (promo_budget_retained_) {
    SessionPromotionBudget::Instance().Release(session_controller_.get());
    promo_budget_retained_ = false;
  }
  if (!context_failed && d_peer_slot_table_primary_) {
    static_cast<void>(cudaFree(d_peer_slot_table_primary_));
  }
  d_peer_slot_table_primary_ = nullptr;
  file_expert_store_.Shutdown();
  if (!context_failed) {
    for (auto& pdev : peer_devices_) {
      if (pdev.device_id >= 0 && cudaSetDevice(pdev.device_id) == cudaSuccess) {
        if (pdev.resident_slab) static_cast<void>(cudaFree(pdev.resident_slab));
        if (pdev.resident_fc1_bias_slab) static_cast<void>(cudaFree(pdev.resident_fc1_bias_slab));
        if (pdev.fc2_bias_gpu) static_cast<void>(cudaFree(pdev.fc2_bias_gpu));
        if (pdev.d_slot_table_peer) static_cast<void>(cudaFree(pdev.d_slot_table_peer));
        if (pdev.d_decode_ws) static_cast<void>(cudaFree(pdev.d_decode_ws));
      }
      pdev.resident_slab = nullptr;
      pdev.resident_fc1_bias_slab = nullptr;
      pdev.fc2_bias_gpu = nullptr;
      pdev.d_slot_table_peer = nullptr;
      pdev.d_decode_ws = nullptr;
    }
  }
  peer_devices_.clear();
  if (restore_dev) {
    static_cast<void>(cudaSetDevice(prev_dev));
  } else if (device_id_ >= 0) {
    static_cast<void>(cudaSetDevice(device_id_));
  }
  if (!ssd_temp_file_.empty()) {
    std::remove(ssd_temp_file_.c_str());
    ssd_temp_file_.clear();
  }
  if (cpu_timing_) {
    std::fprintf(stderr,
                 "QMoEOffload cpu layer=%lld calls=%llu routes=%llu cold_routes=%llu cold_experts=%llu cpu_us=%llu classify_us=%llu "
                 "gap_in_us=%llu gap_in_n=%llu gap_out_us=%llu gap_out_n=%llu t1_us=%llu t2_us=%llu t3_us=%llu inter_n=%llu prep_us=%llu fc1_us=%llu fc2_us=%llu write_us=%llu threads=%d\n",
                 static_cast<long long>(layer_index_), static_cast<unsigned long long>(timing_calls_),
                 static_cast<unsigned long long>(timing_routes_), static_cast<unsigned long long>(timing_cold_routes_),
                 static_cast<unsigned long long>(timing_cold_experts_), static_cast<unsigned long long>(timing_cpu_ns_ / 1000),
                 static_cast<unsigned long long>(timing_classify_ns_ / 1000),
                 static_cast<unsigned long long>(g_gap_in_ns.load() / 1000), static_cast<unsigned long long>(g_gap_in_n.load()),
                 static_cast<unsigned long long>(g_gap_out_ns.load() / 1000), static_cast<unsigned long long>(g_gap_out_n.load()),
                 static_cast<unsigned long long>(g_t1_ns.load() / 1000), static_cast<unsigned long long>(g_t2_ns.load() / 1000),
                 static_cast<unsigned long long>(g_t3_ns.load() / 1000), static_cast<unsigned long long>(g_inter_n.load()),
                 static_cast<unsigned long long>(timing_prep_ns_ / 1000), static_cast<unsigned long long>(timing_fc1_ns_ / 1000),
                 static_cast<unsigned long long>(timing_fc2_ns_ / 1000), static_cast<unsigned long long>(timing_write_ns_ / 1000),
                 cpu_threads_);
  }
  if (resident_log_) {
    std::fprintf(stderr,
                 "QMoEOffload resident layer=%lld slots=%d hit_routes=%llu routes=%llu promotions=%llu complement_writebacks=%llu ssd_hits=%llu ssd_pf_hits=%llu ssd_misses=%llu ssd_read_ms=%llu ssd_read_mib=%llu victim_swaps=%llu victim_swap_fallbacks=%llu\n",
                 static_cast<long long>(layer_index_), resident_slots_ + peer_resident_slots_,
                 static_cast<unsigned long long>(resident_hit_routes_ + peer_prefill_hit_routes_),
                 static_cast<unsigned long long>(resident_total_routes_), static_cast<unsigned long long>(resident_promoted_),
                 static_cast<unsigned long long>(complement_eviction_writebacks_),
                 static_cast<unsigned long long>(ssd_hits), static_cast<unsigned long long>(ssd_pf_hits),
                 static_cast<unsigned long long>(ssd_misses),
                 static_cast<unsigned long long>(ssd_read_ns / 1000000),
                 static_cast<unsigned long long>(ssd_read_bytes >> 20),
                 static_cast<unsigned long long>(victim_swaps_), static_cast<unsigned long long>(victim_swap_fallbacks_));
    if (peer_resident_slots_ > 0) {
      std::fprintf(stderr,
                   "QMoEOffload peer layer=%lld primary_slots=%d peer_dev=%d peer_slots=%d prefill_peer_routes=%llu\n",
                   static_cast<long long>(layer_index_), resident_slots_, peer_device_id_, peer_resident_slots_,
                   static_cast<unsigned long long>(peer_prefill_hit_routes_));
    }
    for (size_t phase = 0; phase < phase_total_routes_.size(); ++phase) {
      std::fprintf(stderr, "QMoEOffload resident_phase layer=%lld phase=%zu hit_routes=%llu routes=%llu\n",
                   static_cast<long long>(layer_index_), phase,
                   static_cast<unsigned long long>(phase_hit_routes_[phase]),
                   static_cast<unsigned long long>(phase_total_routes_[phase]));
    }
  }
  if (resident_log_) {
    std::fprintf(stderr, "QMoEOffload async layer=%lld doorbell_runs=%llu callback_runs=%llu\n",
                 static_cast<long long>(layer_index_), static_cast<unsigned long long>(doorbell_runs_),
                 static_cast<unsigned long long>(callback_runs_));
  }
  if (stream_rows_ > 0 && resident_log_) {
    std::fprintf(stderr,
                 "QMoEOffload stream layer=%lld tiles=%llu experts=%llu routes=%llu cpu_routes=%llu waves=%llu reused_promotions=%llu\n",
                 static_cast<long long>(layer_index_), static_cast<unsigned long long>(stream_tiles_),
                 static_cast<unsigned long long>(stream_experts_), static_cast<unsigned long long>(stream_routes_),
                 static_cast<unsigned long long>(stream_cpu_routes_), static_cast<unsigned long long>(stream_waves_),
                 static_cast<unsigned long long>(stream_reused_promotions_));
  }
}

void QMoEOffload::StageExperts(const int* experts, int count) const {
  uint8_t* const pinned = pinned_ring_.get();
  for (int compact = 0; compact < count; ++compact) {
    const size_t expert = static_cast<size_t>(experts[compact]);
    for (size_t bank = 0; bank < 2; ++bank) {
      const size_t bytes = expert_bytes_[bank];
      const auto* source = static_cast<const uint8_t*>(banks_[bank]->DataRaw()) + expert * bytes;
      std::memcpy(pinned + staging_offsets_[bank] + static_cast<size_t>(compact) * bytes, source, bytes);
    }
    for (size_t bank = 2; bank < 4; ++bank) {
      const int columns = bank == 2 ? 2 * inter_size_ : hidden_size_;
      const int blocks = (bank == 2 ? hidden_size_ : inter_size_) / 32;
      const size_t elements = static_cast<size_t>(columns) * blocks;
      const auto* source = banks_[bank]->Data<MLFloat16>() + expert * elements;
      auto* destination = reinterpret_cast<MLFloat16*>(pinned + staging_offsets_[bank] +
                                                       static_cast<size_t>(compact) * expert_bytes_[bank]);
      if (staging_optimization_ & 1) {
        qmoe::TransposeOffloadScales(source, destination, columns, blocks);
      } else {
        for (int column = 0; column < columns; ++column) {
          for (int block = 0; block < blocks; ++block) {
            destination[static_cast<size_t>(block) * columns + column] =
                source[static_cast<size_t>(column) * blocks + block];
          }
        }
      }
    }
    for (size_t bank = 4; bank < banks_.size(); ++bank) {
      if (!banks_[bank]) continue;
      const size_t bytes = expert_bytes_[bank];
      const auto* source = static_cast<const uint8_t*>(banks_[bank]->DataRaw()) + expert * bytes;
      std::memcpy(pinned + staging_offsets_[bank] + static_cast<size_t>(compact) * bytes, source, bytes);
    }
  }
}

Status QMoEOffload::ComputeInternal(OpKernelContext* context) const {
  if (shared_mode_ || nvfp4_mode_) return ComputeShared(context);
  std::lock_guard<std::mutex> lock(mutex_);
  ORT_RETURN_IF(stream_failed_, "QMoEOffload stream synchronization failed on a previous call.");
  const Tensor* input = context->Input<Tensor>(0);
  const Tensor* router_probs = context->Input<Tensor>(1);
  ORT_RETURN_IF_NOT(input != nullptr && router_probs != nullptr, "QMoEOffload requires input and router_probs.");
  ORT_RETURN_IF_NOT(input->IsDataType<MLFloat16>() && router_probs->IsDataType<MLFloat16>(),
                    "QMoEOffload requires FP16 input and router_probs.");
  ORT_RETURN_IF_NOT(input->Location().device.Type() == OrtDevice::GPU &&
                        router_probs->Location().device.Type() == OrtDevice::GPU,
                    "QMoEOffload activation and router_probs must be on CUDA.");
  const auto& input_shape = input->Shape();
  ORT_RETURN_IF_NOT((input_shape.NumDimensions() == 2 || input_shape.NumDimensions() == 3) &&
                        input_shape[input_shape.NumDimensions() - 1] == hidden_size_,
                    "QMoEOffload input must have shape [tokens,H] or [batch,sequence,H].");
  const int64_t total_rows = input_shape.NumDimensions() == 2
                                 ? input_shape[0]
                                 : static_cast<int64_t>(SafeInt<int64_t>(input_shape[0]) * input_shape[1]);
  const auto& router_shape = router_probs->Shape();
  ORT_RETURN_IF_NOT(router_shape.NumDimensions() == 2 && router_shape[0] == total_rows && router_shape[1] == num_experts_,
                    "QMoEOffload router shape must be [flattened_tokens,E].");
  Tensor* output = context->Output(0, input_shape);
  if (total_rows == 0) return Status::OK();

  cudaStream_t stream = Stream(context);
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
  ORT_RETURN_IF(capture_status != cudaStreamCaptureStatusNone,
                "QMoEOffload cannot execute while the CUDA stream is capturing a graph.");

  auto scratch = GetScratchBuffer<uint8_t>(scratch_bytes_, GetComputeStream(context));
  ORT_RETURN_IF_NOT(scratch != nullptr, "QMoEOffload failed to allocate bounded GPU scratch.");
  StreamDrain drain(stream, stream_failed_);

  uint8_t* const base = scratch.get();
  uint8_t* const pinned = pinned_ring_.get();
  auto* router_scales = reinterpret_cast<float*>(base + offsets_[RouterScales]);
  auto* router_indices = reinterpret_cast<int*>(base + offsets_[RouterIndices]);
  auto* unit_scales = reinterpret_cast<float*>(base + offsets_[UnitScales]);
  auto* identity_permutation = reinterpret_cast<int*>(base + offsets_[IdentityPermutation]);
  auto* route_ids = reinterpret_cast<int*>(base + offsets_[RouteIds]);
  auto* compact_experts = reinterpret_cast<int*>(base + offsets_[CompactExperts]);
  auto* wave_permutation = reinterpret_cast<int*>(base + offsets_[WavePermutation]);
  auto* gathered_input = reinterpret_cast<half*>(base + offsets_[GatheredInput]);
  auto* wave_output = reinterpret_cast<half*>(base + offsets_[WaveOutput]);
  auto* contributions = reinterpret_cast<half*>(base + offsets_[Contributions]);
  auto* route_bias = banks_[5] ? reinterpret_cast<half*>(base + offsets_[RouteBias]) : nullptr;
  auto* workspace = reinterpret_cast<char*>(base + offsets_[RunnerWorkspace]);
  auto* host_indices = reinterpret_cast<int*>(pinned + host_indices_offset_);
  auto* host_routes = reinterpret_cast<int*>(pinned + host_routes_offset_);
  auto* host_compact = reinterpret_cast<int*>(pinned + host_compact_offset_);

  ck::ActivationParams activation_params(activation_type_);
  activation_params.alpha = activation_alpha_;
  activation_params.beta = activation_beta_;
  activation_params.limit = swiglu_limit_;
  activation_params.swiglu_fusion = swiglu_fusion_;
  const ck::MOEParallelismConfig parallelism;
  const auto quant_params = ck::QuantParams::GroupWise(32, base + offsets_[Fc1Scales], base + offsets_[Fc2Scales]);
  const void* fc1_bias = banks_[4] ? reinterpret_cast<const void*>(base + offsets_[Fc1Bias]) : nullptr;

  for (int64_t row_offset = 0; row_offset < total_rows;) {
    const int tile_rows = static_cast<int>(std::min<int64_t>(token_tile_size_, total_rows - row_offset));
    const int route_count = SafeInt<int>(tile_rows) * k_;
    const size_t activation_offset = SafeInt<size_t>(row_offset) * hidden_size_;
    const size_t router_offset = SafeInt<size_t>(row_offset) * num_experts_;
    const half* tile_input = reinterpret_cast<const half*>(input->DataRaw()) + activation_offset;
    half* tile_output = reinterpret_cast<half*>(output->MutableDataRaw()) + activation_offset;
    const half* tile_router = reinterpret_cast<const half*>(router_probs->DataRaw()) + router_offset;

    LaunchSoftmaxTopK(tile_router, router_scales, router_indices, tile_rows, num_experts_,
                      static_cast<int>(k_), normalize_routing_weights_, stream);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        host_indices, router_indices, SafeInt<size_t>(route_count) * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_RETURN_IF_ERROR(drain.Synchronize());

    ORT_RETURN_IF_NOT(qmoe::InitializeOffloadRoutes(
                          host_indices, route_count, num_experts_, static_cast<int>(k_), expert_to_slot_.data()),
                      "QMoEOffload observed an out-of-range or duplicate top-k expert index.");
    CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMetadata(
        unit_scales, identity_permutation, std::max(route_count, max_wave_routes_), stream));

    for (int first_expert = 0; first_expert < num_experts_;) {
      const qmoe::OffloadWave wave = qmoe::MakeOffloadWave(
          host_indices, route_count, num_experts_, first_expert, expert_wave_size_,
          expert_to_slot_.data(), wave_experts_.data(), host_routes, host_compact);
      first_expert = wave.next_expert;
      if (wave.expert_count == 0) break;

      const int compute_rows = std::max(wave.route_count, kGroupedMoeMinRows);
      for (int row = wave.route_count; row < compute_rows; ++row) {
        host_routes[row] = host_routes[0];
        host_compact[row] = host_compact[0];
      }
      StageExperts(wave_experts_.data(), wave.expert_count);
      if (staging_optimization_ & 2) {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(base, pinned, expert_slab_bytes_, cudaMemcpyHostToDevice, stream));
      } else {
        for (size_t bank = 0; bank < banks_.size(); ++bank) {
          if (expert_bytes_[bank] == 0) continue;
          const size_t bytes = SafeInt<size_t>(wave.expert_count) * expert_bytes_[bank];
          CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
              base + offsets_[bank], pinned + staging_offsets_[bank], bytes, cudaMemcpyHostToDevice, stream));
        }
      }
      const size_t metadata_bytes = SafeInt<size_t>(compute_rows) * sizeof(int);
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(route_ids, host_routes, metadata_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
          compact_experts, host_compact, metadata_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
          tile_input, route_ids, gathered_input, compute_rows, hidden_size_, static_cast<int>(k_), stream));

      runner_->runMoe(gathered_input, nullptr, compact_experts, unit_scales,
                      base + offsets_[Fc1Weights], fc1_bias, activation_type_,
                      base + offsets_[Fc2Weights], nullptr, quant_params,
                      compute_rows, hidden_size_, inter_size_, wave.expert_count, 1,
                      workspace, wave_output, wave_permutation, parallelism, activation_params, {}, stream);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
          wave_output, route_ids, contributions, wave.route_count, hidden_size_, tile_rows, static_cast<int>(k_), stream));
      if (route_bias != nullptr) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
            reinterpret_cast<const half*>(base + offsets_[Fc2Bias]), compact_experts, route_ids,
            route_bias, wave.route_count, hidden_size_, wave.expert_count, stream));
      }
      CUDA_RETURN_IF_ERROR(drain.Synchronize());
    }

    ck::finalizeMoeRoutingKernelLauncher<half, half, half>(
        contributions, tile_output, route_bias, router_scales, identity_permutation, nullptr,
        identity_permutation, nullptr, tile_rows, hidden_size_, static_cast<int>(k_),
        route_count, parallelism, false, stream);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    row_offset += tile_rows;
  }
  CUDA_RETURN_IF_ERROR(drain.Wait());
  return Status::OK();
}

void QMoEOffload::InitializeNvfp4Offload(const OpKernelInfo& info) {
  const int64_t expected_block_size = int3_bank_mode_
                                          ? static_cast<int64_t>(int3_block_size_)
                                      : int2_bank_mode_
                                          ? static_cast<int64_t>(int2_block_size_)
                                          : ((mxfp4_mode_ || int4_bank_mode_) ? 32 : 16);
  // MoEBase defaults an omitted block_size to 0, whereas QMoE (which admitted this node) treats an omitted value as
  // -1 and normalizes it to the quant_type's fixed block size. Re-read with the QMoE default so both agree.
  const int64_t declared_block_size = info.GetAttrOrDefault<int64_t>("block_size", -1);
  if (int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) {
    ORT_ENFORCE(declared_block_size == expected_block_size,
                "QMoEOffload INT4/INT3/INT2 mode requires explicit block_size=", expected_block_size, ", got ", declared_block_size, ".");
  } else {
    ORT_ENFORCE(declared_block_size == -1 || declared_block_size == expected_block_size,
                "QMoEOffload FP4 mode requires block_size=", expected_block_size, ", got ", declared_block_size, ".");
  }
  block_size_ = expected_block_size;
  const auto prepacked = info.GetAttrOrDefault<int64_t>("weights_prepacked", -1);
  const bool is_int_bank_mode = int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_;
  // MXFP4 relu2 runs on the schema N-packed [E, K, N/2] banks with FC1 width I (not 2*I).
  relu2_mode_ = mxfp4_mode_ && !is_int_bank_mode &&
                activation_type_ == onnxruntime::llm::kernels::cutlass_kernels::ActivationType::Relu2;
  fc1_mult_ = relu2_mode_ ? 1 : 2;
  if (int3_bank_mode_) {
    ORT_ENFORCE(prepacked == 0, "QMoEOffload INT3 mode requires weights_prepacked=0.");
  } else if (relu2_mode_) {
    ORT_ENFORCE(prepacked != 1, "QMoEOffload MXFP4 relu2 mode requires N-packed weights (weights_prepacked!=1).");
    ORT_ENFORCE(v4_planned_mode_, "QMoEOffload MXFP4 relu2 mode requires planned offload.");
    fp4_row_major_ = false;
  } else {
    ORT_ENFORCE(prepacked == 1, "QMoEOffload FP4/INT4/INT2 mode requires weights_prepacked=1.");
  }
  ORT_ENFORCE((relu2_mode_ ||
               (activation_type_ == onnxruntime::llm::kernels::cutlass_kernels::ActivationType::Swiglu &&
                (int3_bank_mode_ ? (swiglu_fusion_ == 1) : (swiglu_fusion_ == 0 || swiglu_fusion_ == 1)))) &&
                  !use_sparse_mixer_,
              "QMoEOffload FP4/INT4/INT3 mode requires interleaved SwiGLU activation (or relu2 for MXFP4) and "
              "use_sparse_mixer=0.");
  // QMoE has no separate FC3 and the offload banks are always interleaved, so an omitted/zero swiglu_fusion means
  // interleaved (as in the non-offload QMoE path). CUTLASS reads 0 as separate gate/value halves, so normalize it
  // before the value reaches workspace planning or the runner activation parameters.
  if (!relu2_mode_) {
    swiglu_fusion_ = 1;
  }

  for (int index : {8, 9, 10, 11, 12, 13, 17, 18, 19, 20}) {
    ORT_ENFORCE(!InputExists(info, index), "QMoEOffload FP4/INT4 unsupported input slot ", index, " is present.");
  }
  if (InputExists(info, 14)) {
    ORT_ENFORCE(routing_type_ == 1 && !int3_bank_mode_,
                "QMoEOffload input slot 14 (router_bias) requires sigmoid routing on non-INT3 banks.");
  }

  layer_index_ = v4_planned_mode_ ? static_cast<int64_t>(v4_plan_.layer_index)
                                  : info.GetAttrOrDefault<int64_t>("layer_index", 0);
  if (layer_index_ < 0) layer_index_ = 0;

  // Check if using contiguous expert_blocks or 6-input NVFP4/MXFP4/INT4 CPU bank tensors.
  const bool has_blocks_21 = !v4_planned_mode_ && InputExists(info, 21);
  const bool has_blocks_2 = !v4_planned_mode_ && !has_blocks_21 &&
                            info.GetAttrOrDefault<int64_t>("layout_version", -1) == 1 &&
                            InputExists(info, 2) && !InputExists(info, 5);
  if (has_blocks_21 || has_blocks_2) {
    ORT_ENFORCE(!relu2_mode_, "QMoEOffload MXFP4 relu2 mode does not support expert_blocks inputs.");
    const int blk_slot = has_blocks_21 ? 21 : 2;
    v3_compact_shared_ = has_blocks_2;
    const auto hidden = info.GetAttrOrDefault<int64_t>("hidden_size", 0);
    const auto inter = info.GetAttrOrDefault<int64_t>("inter_size", 0);
    const bool layout_ok = (mxfp4_mode_ && !int4_bank_mode_)
                               ? qmoe_shared::MakeMxfp4ExpertBlockLayout(hidden, inter, &nvfp4_layout_)
                               : qmoe_shared::MakeNvfp4ExpertBlockLayout(hidden, inter, &nvfp4_layout_);
    ORT_ENFORCE(layout_ok, "QMoEOffload FP4 shared mode has invalid dimensions.");
    ORT_ENFORCE(info.TryGetConstantInput(blk_slot, &expert_blocks_) && expert_blocks_ &&
                    expert_blocks_->IsDataType<uint8_t>() &&
                    expert_blocks_->Location().device.Type() == OrtDevice::CPU &&
                    expert_blocks_->Shape().NumDimensions() == 2 &&
                    expert_blocks_->Shape()[0] > 0 &&
                    expert_blocks_->Shape()[1] == static_cast<int64_t>(nvfp4_layout_.stride),
                "QMoEOffload FP4 expert_blocks must be CPU uint8 [E, stride].");
    num_experts_ = static_cast<int>(expert_blocks_->Shape()[0]);
    hidden_size_ = static_cast<int>(hidden);
    inter_size_ = static_cast<int>(inter);
  } else {
    ORT_ENFORCE(info.TryGetConstantInput(2, &nvfp4_fc1_w_) && nvfp4_fc1_w_ &&
                    info.TryGetConstantInput(3, &nvfp4_fc1_s_) && nvfp4_fc1_s_ &&
                    info.TryGetConstantInput(5, &nvfp4_fc2_w_) && nvfp4_fc2_w_ &&
                    info.TryGetConstantInput(6, &nvfp4_fc2_s_) && nvfp4_fc2_s_,
                "QMoEOffload bank mode requires constant CPU initializers for slots 2, 3, 5, 6.");
    if (int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) {
      ORT_ENFORCE((nvfp4_fc1_s_->IsDataType<BFloat16>() || nvfp4_fc1_s_->IsDataType<MLFloat16>()) &&
                      nvfp4_fc1_s_->GetElementType() == nvfp4_fc2_s_->GetElementType(),
                  "QMoEOffload INT4/INT3/INT2 bank mode requires FP16 or BF16 block scales.");
      ORT_ENFORCE(is_bf16_ ? nvfp4_fc1_s_->IsDataType<BFloat16>() : nvfp4_fc1_s_->IsDataType<MLFloat16>(),
                  "QMoEOffload INT4/INT3/INT2 scale dtype must match activation dtype.");
    } else if (mxfp4_mode_) {
      ORT_ENFORCE(nvfp4_fc1_s_->IsDataType<Float8E8M0>() && nvfp4_fc2_s_->IsDataType<Float8E8M0>(),
                  "QMoEOffload MXFP4 requires Float8E8M0 block scales.");
    } else {
      ORT_ENFORCE(nvfp4_fc1_s_->IsDataType<Float8E4M3FN>() && nvfp4_fc2_s_->IsDataType<Float8E4M3FN>(),
                  "QMoEOffload NVFP4 requires Float8E4M3FN block scales.");
    }
    for (const Tensor* t : {nvfp4_fc1_w_, nvfp4_fc1_s_, nvfp4_fc2_w_, nvfp4_fc2_s_}) {
      ORT_ENFORCE(t->Location().device.Type() == OrtDevice::CPU && t->DataRaw() != nullptr,
                  "QMoEOffload expert weights/scales must be on CPU.");
    }
    const auto& fc1_shape = nvfp4_fc1_w_->Shape();
    const auto& fc2_shape = nvfp4_fc2_w_->Shape();
    const uint64_t scale_elem_bytes = (int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) ? sizeof(uint16_t) : sizeof(uint8_t);
    const int64_t min_k_tile = (int4_bank_mode_ || int2_bank_mode_) ? 64 : 32;
    const auto bank_dims =
        int3_bank_mode_
            ? qmoe::ResolveInt3BankDims(fc1_shape, fc2_shape, expected_block_size,
                                        nvfp4_fc1_s_->SizeInBytes(), nvfp4_fc2_s_->SizeInBytes(), scale_elem_bytes)
            : qmoe::ResolveNvfp4BankDims(fc1_shape, fc2_shape, expected_block_size,
                                         nvfp4_fc1_s_->SizeInBytes(), nvfp4_fc2_s_->SizeInBytes(), scale_elem_bytes,
                                         int2_bank_mode_ ? 4 : 2, min_k_tile, fc1_mult_);
    ORT_ENFORCE(bank_dims.valid,
                "QMoEOffload weight/scale banks are inconsistent: fc1_weights=", fc1_shape,
                ", fc2_weights=", fc2_shape, ", fc1_scales_bytes=", nvfp4_fc1_s_->SizeInBytes(),
                ", fc2_scales_bytes=", nvfp4_fc2_s_->SizeInBytes(),
                ". Expected valid weight shapes with [E,N,K/",
                expected_block_size, "] block scales.");
    num_experts_ = static_cast<int>(fc1_shape[0]);
    hidden_size_ = static_cast<int>(bank_dims.hidden);
    inter_size_ = static_cast<int>(bank_dims.inter);
    const bool layout_ok = (!int4_bank_mode_ || (hidden_size_ % 64 == 0 && inter_size_ % 64 == 0)) &&
                           (int3_bank_mode_
                                ? qmoe_shared::MakeInt3ExpertBlockLayout(
                                      hidden_size_, inter_size_, int3_block_size_, &nvfp4_layout_)
                            : int2_bank_mode_
                                ? qmoe_shared::MakeInt2ExpertBlockLayout(
                                      hidden_size_, inter_size_, int2_block_size_, &nvfp4_layout_)
                                : ((mxfp4_mode_ && !int4_bank_mode_)
                                       ? qmoe_shared::MakeMxfp4ExpertBlockLayout(hidden_size_, inter_size_, &nvfp4_layout_,
                                                                                 fc1_mult_)
                                       : qmoe_shared::MakeNvfp4ExpertBlockLayout(hidden_size_, inter_size_, &nvfp4_layout_)));
    ORT_ENFORCE(layout_ok, "QMoEOffload dimensions are invalid.");
    const auto& fc1_s_shape = nvfp4_fc1_s_->Shape();
    const auto& fc2_s_shape = nvfp4_fc2_s_->Shape();
    const int64_t scale_group = int3_bank_mode_
                                    ? static_cast<int64_t>(int3_block_size_)
                                : int2_bank_mode_
                                    ? static_cast<int64_t>(int2_block_size_)
                                    : ((mxfp4_mode_ || int4_bank_mode_) ? 32 : 16);
    ORT_ENFORCE(fc1_s_shape.NumDimensions() == 3 && fc2_s_shape.NumDimensions() == 3 &&
                    fc1_s_shape[0] == num_experts_ && fc2_s_shape[0] == num_experts_ &&
                    fc1_s_shape[1] == fc1_mult_ * static_cast<int64_t>(inter_size_) &&
                    fc1_s_shape[2] == static_cast<int64_t>(hidden_size_) / scale_group &&
                    fc2_s_shape[1] == static_cast<int64_t>(hidden_size_) &&
                    fc2_s_shape[2] == static_cast<int64_t>(inter_size_) / scale_group,
                "QMoEOffload block scale shapes must be [E, fc1_mult*I, H/block_size] and [E, H, I/block_size].");
    ORT_ENFORCE(!relu2_mode_ || (!InputExists(info, 4) && !InputExists(info, 7)),
                "QMoEOffload MXFP4 relu2 mode does not support expert biases.");
    if (!int4_bank_mode_ && !int3_bank_mode_ && !int2_bank_mode_) {
      if (InputExists(info, 15)) {
        ORT_ENFORCE(info.TryGetConstantInput(15, &nvfp4_fc1_g_) && nvfp4_fc1_g_ &&
                        nvfp4_fc1_g_->Location().device.Type() == OrtDevice::CPU &&
                        nvfp4_fc1_g_->IsDataType<float>() &&
                        nvfp4_fc1_g_->Shape().Size() >= static_cast<int64_t>(num_experts_),
                    "QMoEOffload fc1_global_scale must be a constant CPU float initializer with at least E elements.");
      } else {
        ORT_ENFORCE(mxfp4_mode_,
                    "QMoEOffload NVFP4 requires fc1_global_scale at slot 15.");
      }
      if (InputExists(info, 16)) {
        ORT_ENFORCE(info.TryGetConstantInput(16, &nvfp4_fc2_g_) && nvfp4_fc2_g_ &&
                        nvfp4_fc2_g_->Location().device.Type() == OrtDevice::CPU &&
                        nvfp4_fc2_g_->IsDataType<float>() &&
                        nvfp4_fc2_g_->Shape().Size() >= static_cast<int64_t>(num_experts_),
                    "QMoEOffload fc2_global_scale must be a constant CPU float initializer with at least E elements.");
      } else {
        ORT_ENFORCE(mxfp4_mode_,
                    "QMoEOffload NVFP4 requires fc2_global_scale at slot 16.");
      }
    }
    if (!nvfp4_fc1_g_ || !nvfp4_fc2_g_) {
      default_global_scales_.assign(static_cast<size_t>(num_experts_), 1.0f);
    }
    if (!mxfp4_mode_ && !int4_bank_mode_ && !int3_bank_mode_ && !int2_bank_mode_) {
      auto check_fast_scales = [this](const Tensor* g_tensor) -> bool {
        const float* scales = g_tensor ? g_tensor->Data<float>() : default_global_scales_.data();
        if (!scales) return false;
        for (int e = 0; e < num_experts_; ++e) {
          if (!onnxruntime::llm::kernels::moe_gemv::IsNvfp4DecodeFastScale(scales[e])) {
            return false;
          }
        }
        return true;
      };
      nvfp4_fc1_decode_scale_eligible_ = check_fast_scales(nvfp4_fc1_g_);
      nvfp4_fc2_decode_scale_eligible_ = check_fast_scales(nvfp4_fc2_g_);
    }
    if (InputExists(info, 4)) {
      ORT_ENFORCE(info.TryGetConstantInput(4, &nvfp4_fc1_b_) && nvfp4_fc1_b_ != nullptr &&
                      nvfp4_fc1_b_->Location().device.Type() == OrtDevice::CPU &&
                      nvfp4_fc1_b_->DataRaw() != nullptr,
                  "QMoEOffload fc1_bias must be a constant CPU initializer.");
      ORT_ENFORCE(is_bf16_ ? nvfp4_fc1_b_->IsDataType<BFloat16>() : nvfp4_fc1_b_->IsDataType<MLFloat16>(),
                  "QMoEOffload fc1_bias dtype must match activation dtype.");
      ORT_ENFORCE(nvfp4_fc1_b_->Shape().NumDimensions() == 2 &&
                      nvfp4_fc1_b_->Shape()[0] == num_experts_ &&
                      nvfp4_fc1_b_->Shape()[1] == 2 * static_cast<int64_t>(inter_size_),
                  "QMoEOffload fc1_bias shape must be [E, 2*I].");
    }
    if (InputExists(info, 7)) {
      ORT_ENFORCE(info.TryGetConstantInput(7, &nvfp4_fc2_b_) && nvfp4_fc2_b_ != nullptr,
                  "QMoEOffload fc2_bias must be constant.");
      ORT_ENFORCE(is_bf16_ ? nvfp4_fc2_b_->IsDataType<BFloat16>() : nvfp4_fc2_b_->IsDataType<MLFloat16>(),
                  "QMoEOffload fc2_bias dtype must match activation dtype.");
      ORT_ENFORCE(nvfp4_fc2_b_->Shape().NumDimensions() == 2 &&
                      nvfp4_fc2_b_->Shape()[0] == num_experts_ &&
                      nvfp4_fc2_b_->Shape()[1] == static_cast<int64_t>(hidden_size_),
                  "QMoEOffload fc2_bias shape must be [E, H].");
      if (nvfp4_fc2_b_->Location().device.Type() == OrtDevice::CPU) {
        fc2_bias_gpu_bytes_ = nvfp4_fc2_b_->SizeInBytes();
        fc2_bias_gpu_ = GetTransientScratchBuffer<uint8_t>(fc2_bias_gpu_bytes_);
        CUDA_CALL_THROW(cudaMemcpy(fc2_bias_gpu_.get(), nvfp4_fc2_b_->DataRaw(), fc2_bias_gpu_bytes_,
                                   cudaMemcpyHostToDevice));
      }
    }
  }

  ORT_ENFORCE(k_ > 0 && k_ <= num_experts_, "QMoEOffload NVFP4 k must be in [1,E].");
  const auto tile = info.GetAttrOrDefault<int64_t>("token_tile_size", 32);
  const auto gpu_limit = v4_planned_mode_
                             ? static_cast<int64_t>(v4_policy_.device_working_bytes)
                             : info.GetAttrOrDefault<int64_t>("gpu_working_bytes", int64_t{256} << 20);
  const auto pinned_limit = v4_planned_mode_
                                ? static_cast<int64_t>(v4_policy_.pinned_bytes)
                                : info.GetAttrOrDefault<int64_t>("pinned_staging_bytes", int64_t{32} << 20);
  token_tile_size_ = static_cast<int>(tile);
  const int default_max_sync_tile = (int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) ? 256 : token_tile_size_;
  max_sync_tile_tokens_ = static_cast<int>(
      info.GetAttrOrDefault<int64_t>("max_sync_tile_tokens",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_MAX_SYNC_TILE_TOKENS", default_max_sync_tile)));
  async_max_tokens_ = v4_planned_mode_
                          ? static_cast<int>(v4_policy_.async_max_tokens)
                          : static_cast<int>(
                                info.GetAttrOrDefault<int64_t>("async_max_tokens",
                                                               ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_ASYNC_MAX_TOKENS", 8)));
  const int default_stream_min_tokens = std::max(1, token_tile_size_ + 1);
  stream_min_tokens_ = static_cast<int>(
      info.GetAttrOrDefault<int64_t>("stream_min_tokens",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_MIN_TOKENS", default_stream_min_tokens)));
  max_routes_ = SafeInt<int>(std::max(max_sync_tile_tokens_, async_max_tokens_)) * k_;
  shared_gpu_limit_ = static_cast<size_t>(gpu_limit);
  shared_pinned_limit_ = static_cast<size_t>(pinned_limit);
  min_expert_weight_ = v4_planned_mode_ ? v4_policy_.min_expert_weight : 0.0f;
  if (!v4_planned_mode_) {
    const std::string env_min_w = GetEnvironmentVar("ORT_QMOE_MIN_EXPERT_WEIGHT");
    if (!env_min_w.empty()) {
      onnxruntime::moe_offload::MoeOffloadSessionPolicy::TryParseFloat01(env_min_w, min_expert_weight_);
    }
  }
  skip_tail_cold_only_ =
      v4_planned_mode_ ? v4_policy_.skip_tail_cold_only
                       : (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SKIP_TAIL_COLD_ONLY", 1) == 1);
  renorm_after_prune_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_RENORM_AFTER_PRUNE", 0) == 1;

  if (v4_planned_mode_) {
    deterministic_replay_ =
        ParseEnvironmentVariableWithDefault<int>(
            "ORT_QMOE_DETERMINISTIC_REPLAY",
            ParseEnvironmentVariableWithDefault<int>("ORT_FORCE_DETERMINISTIC_MOE", 0)) == 1;
    resident_slots_ = std::clamp(static_cast<int>(v4_plan_.resident_slots), 0, num_experts_);
    base_resident_slots_ = resident_slots_;
    core_resident_slots_ = std::clamp(
        static_cast<int>(v4_plan_.core_resident_slots > 0 ? v4_plan_.core_resident_slots : resident_slots_),
        0, resident_slots_);
    max_resident_slots_ = resident_slots_;
    configured_decode_extension_slots_ = 0;
    decode_extension_slots_ = 0;
    spare_slots_ = std::clamp(static_cast<int>(v4_plan_.spare_slots), 0, 2);
    if (resident_slots_ == 0 || (resident_slots_ == num_experts_ && core_resident_slots_ >= num_experts_) ||
        deterministic_replay_) {
      spare_slots_ = 0;
    }
    dummy_slots_ = 0;
    physical_slots_ = resident_slots_ + spare_slots_ + dummy_slots_;
    max_physical_slots_ = physical_slots_;
    dummy_slot_index_ = -1;
  } else {
    deterministic_replay_ =
        info.GetAttrOrDefault<int64_t>("deterministic_replay",
                                       ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_DETERMINISTIC_REPLAY", 0)) == 1;
    const int default_resident_slots = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_SLOTS", 0);
    resident_slots_ = std::clamp(
        static_cast<int>(info.GetAttrOrDefault<int64_t>("resident_slots", default_resident_slots)), 0, num_experts_);
    const int resident_scale_pct = std::clamp(
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_RESIDENT_SCALE_PCT",
#if defined(_WIN32)
                                                 62
#else
                                                 100
#endif
                                                 ),
        10, 120);
    if (resident_scale_pct != 100 && resident_slots_ > 0 && resident_slots_ < num_experts_) {
      resident_slots_ = std::clamp((resident_slots_ * resident_scale_pct) / 100, 1, num_experts_);
    }
    const int max_resident_slots =
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_MAX_RESIDENT_SLOTS_PER_LAYER", num_experts_);
    if (max_resident_slots >= 0 && resident_slots_ > max_resident_slots) {
      resident_slots_ = max_resident_slots;
    }
    base_resident_slots_ = resident_slots_;
    const int default_ext_slots = 0;
    configured_decode_extension_slots_ = std::clamp(
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_DECODE_EXTENSION_SLOTS", default_ext_slots),
        0, std::max(0, num_experts_ - resident_slots_));
    decode_extension_slots_ = configured_decode_extension_slots_;
    resident_slots_ += decode_extension_slots_;
    const int default_spare_slots = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_SPARE_SLOTS", 0);
#if defined(_WIN32)
    if (std::getenv("ORT_QMOE_SHARED_SPARE_SLOTS") != nullptr) {
      spare_slots_ = std::clamp(default_spare_slots, 0, 16);
    } else {
      spare_slots_ = std::clamp(
          static_cast<int>(info.GetAttrOrDefault<int64_t>("spare_slots", 2)), 0, 2);
    }
#else
    if (std::getenv("ORT_QMOE_SHARED_SPARE_SLOTS") != nullptr) {
      spare_slots_ = std::clamp(default_spare_slots, 0, 16);
    } else {
      spare_slots_ = std::clamp(
          static_cast<int>(info.GetAttrOrDefault<int64_t>("spare_slots", default_spare_slots)), 0, 16);
    }
#endif
    if (resident_slots_ == 0 || resident_slots_ == num_experts_ || deterministic_replay_) spare_slots_ = 0;
    dummy_slots_ = 0;  // MoeGemvFp4DecodeKernel natively skips slot < 0 without reading weights!
    physical_slots_ = resident_slots_ + spare_slots_ + dummy_slots_;
    core_resident_slots_ = resident_slots_;
    max_resident_slots_ = resident_slots_;
    max_physical_slots_ = physical_slots_;
    dummy_slot_index_ = -1;
  }
  last_cold_routes_.resize(num_experts_);
  expert_presence_ema_.assign(num_experts_, 0.0f);

  const bool is_int_bank = int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_;
  if (int3_bank_mode_) {
    resident_bank_bytes_ = {
        static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * ((hidden_size_ * 3) / 8)),
        static_cast<size_t>(SafeInt<size_t>(hidden_size_) * ((inter_size_ * 3) / 8)),
        static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * (hidden_size_ / int3_block_size_) * sizeof(uint16_t)),
        static_cast<size_t>(SafeInt<size_t>(hidden_size_) * (inter_size_ / int3_block_size_) * sizeof(uint16_t)),
        sizeof(float),
        sizeof(float)};
  } else if (int2_bank_mode_) {
    resident_bank_bytes_ = {
        static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * (hidden_size_ / 4)),
        static_cast<size_t>(SafeInt<size_t>(hidden_size_) * (inter_size_ / 4)),
        static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * (hidden_size_ / int2_block_size_) * sizeof(uint16_t)),
        static_cast<size_t>(SafeInt<size_t>(hidden_size_) * (inter_size_ / int2_block_size_) * sizeof(uint16_t)),
        sizeof(float),
        sizeof(float)};
  } else {
    const size_t fp4_scale_group = (mxfp4_mode_ && !int4_bank_mode_) ? 32 : 16;
    resident_bank_bytes_ = {
        static_cast<size_t>(SafeInt<size_t>(fc1_mult_) * inter_size_ * (hidden_size_ / 2)),
        static_cast<size_t>(SafeInt<size_t>(hidden_size_) * (inter_size_ / 2)),
        static_cast<size_t>(SafeInt<size_t>(fc1_mult_) * inter_size_ * (hidden_size_ / fp4_scale_group)),
        static_cast<size_t>(SafeInt<size_t>(hidden_size_) * (inter_size_ / fp4_scale_group)),
        sizeof(float),
        sizeof(float)};
  }

  const int default_group_calls = is_int_bank ? 64 : 32;
  group_calls_ = std::clamp(
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_GROUPED_CALLS", default_group_calls), 1, 64);
  const int default_async = v4_planned_mode_
                                ? ((v4_plan_.enable_hybrid_cpu_decode || resident_slots_ == num_experts_) ? 1 : 0)
                                : ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_ASYNC", allow_cuda_graph_ ? 1 : 0);
  async_ = (default_async == 1) && (resident_slots_ > 0 || v4_planned_mode_ || info.GetAttrOrDefault<int64_t>("stream_rows", 0) == 0);
  pool_task_batch_ = deterministic_replay_ ? 1 : std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_POOL_TASK_BATCH", 1), 1, 16);
  const int phys_cores = std::clamp(qmoe::DiscoverPhysicalCoreCount(), 1, 64);
  const int logical_cpus = std::max(phys_cores, static_cast<int>(std::thread::hardware_concurrency()));
  const int default_cpu_threads =
      (phys_cores >= 8 && logical_cpus >= phys_cores * 2)
          ? std::clamp(std::min(logical_cpus - 4, phys_cores + phys_cores / 2 + 2), phys_cores, 64)
          : phys_cores;
  cpu_threads_ = (v4_planned_mode_ && v4_policy_.cpu_threads > 0)
                     ? static_cast<int>(v4_policy_.cpu_threads)
                     : std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_THREADS", default_cpu_threads), 1, 256);
  unified_cpu_service_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_UNIFIED_CPU_SERVICE", 1) == 1;
  continuous_decay_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_CONTINUOUS_DECAY", 1) == 1;
  bg_promo_stream_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_BG_PROMO_STREAM", 1) == 1;
  cpu_fp16_boundaries_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_FP16_BOUNDARIES", 0) == 1;
  // Integer-bank tile and wave defaults shrink to fit the working budgets below; explicit settings are honored.
  // Planned non-integer banks (NVFP4/MXFP4) always shrink, as before, and disable streaming if nothing fits.
  shrink_stream_tile_ = false;
  bool shrink_stream_wave = false;
  const int default_int_stream_rows =
      (int3_bank_mode_ || int2_bank_mode_ || shared_gpu_limit_ >= (size_t{256} << 20)) ? 8192 : 2048;
  const int default_stream_rows =
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_ROWS",
                                               is_int_bank ? default_int_stream_rows : 0);
  const int min_resident_slots = std::min(resident_slots_, core_resident_slots_);
  const bool cpu_disabled_streaming =
      (v4_planned_mode_ &&
       v4_policy_.cpu_execution == onnxruntime::moe_offload::CpuExecutionMode::kDisabled &&
       min_resident_slots < num_experts_);
  // relu2 prefill always streams its cold experts to the GPU (the dequantized grouped GEMM per wave), whether or not
  // decode runs them on the CPU through the async doorbell path.
  const bool relu2_gpu_streaming = relu2_mode_ && !is_int_bank && v4_planned_mode_ && min_resident_slots < num_experts_;
  if (relu2_mode_ && v4_policy_.cpu_execution == onnxruntime::moe_offload::CpuExecutionMode::kDisabled) {
    async_ = false;
    doorbell_enabled_ = false;
  }
  if (cpu_disabled_streaming || relu2_gpu_streaming) {
    if (cpu_disabled_streaming) {
      async_ = false;
      doorbell_enabled_ = false;
    }
    stream_rows_ = std::max({token_tile_size_, max_sync_tile_tokens_, std::max(1, async_max_tokens_)});
    if (relu2_mode_ && !is_int_bank) {
      // Cold relu2 experts are dequantized into a grouped GEMM per wave, so a prefill-sized tile streams each cold
      // expert once per chunk instead of once per token tile; FitStreamTileAndWave below shrinks it to the budget.
      // The default matches 4096-token prefill chunks (one streaming pass per chunk). Calls with fewer rows (smaller
      // chunks, decode) tile by their own row count, so only the budget fit below sees the larger tile. Up to 32768
      // rows, so a prompt prefilled in one long chunk streams its cold experts once.
      stream_rows_ = std::max(stream_rows_, std::clamp(ParseEnvironmentVariableWithDefault<int>(
                                                           "ORT_QMOE_SHARED_STREAM_ROWS", 4096),
                                                       1, 32768));
    }
    stream_min_tokens_ = 1;
    stream_min_rows_ = 1;
    const int default_disabled_wave =
        is_int_bank
            ? std::min(16, static_cast<int>(v4_policy_.prefill_wave_experts))
            : static_cast<int>(v4_policy_.prefill_wave_experts);
    stream_wave_ = std::clamp(default_disabled_wave, 1, num_experts_);
    shrink_stream_tile_ = !is_int_bank;
    shrink_stream_wave = true;
    stream_promotions_ = 0;
    stream_gpu_limit_ = shared_gpu_limit_;
    stream_pinned_limit_ = shared_pinned_limit_;
  } else {
    stream_rows_ = std::clamp(
        static_cast<int>(info.GetAttrOrDefault<int64_t>("stream_rows", default_stream_rows)), 0, 8192);
    if (is_int_bank && stream_rows_ > 0 && min_resident_slots >= num_experts_) {
      stream_rows_ = 0;
    }
  }
  prefill_chunk_tokens_ = static_cast<int>(
      info.GetAttrOrDefault<int64_t>("prefill_chunk_tokens",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_CHUNK_TOKENS", stream_rows_)));
  stream_promotion_reuse_ = !deterministic_replay_ && (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_PROMOTION_REUSE", 0) == 1);
  if (stream_rows_ > 0 && !cpu_disabled_streaming && !relu2_gpu_streaming) {
    const int default_min_rows = ParseEnvironmentVariableWithDefault<int>(
        "ORT_QMOE_SHARED_STREAM_MIN_ROWS", is_int_bank ? 8 : 16);
    int default_wave = ParseEnvironmentVariableWithDefault<int>(
        "ORT_QMOE_SHARED_STREAM_WAVE",
        is_int_bank ? 16 : 32);
    if (v4_planned_mode_ && std::getenv("ORT_QMOE_SHARED_STREAM_WAVE") == nullptr &&
        v4_policy_.prefill_wave_experts > 0) {
      default_wave = std::min(default_wave, static_cast<int>(v4_policy_.prefill_wave_experts));
    }
    stream_min_rows_ = std::clamp(
        static_cast<int>(info.GetAttrOrDefault<int64_t>("stream_min_rows", default_min_rows)), 1, 8192);
    stream_wave_ = std::clamp(
        static_cast<int>(info.GetAttrOrDefault<int64_t>("stream_wave", default_wave)), 1, num_experts_);
    int64_t explicit_attr = 0;
    shrink_stream_tile_ = is_int_bank ? (std::getenv("ORT_QMOE_SHARED_STREAM_ROWS") == nullptr &&
                                         !info.GetAttr<int64_t>("stream_rows", &explicit_attr).IsOK())
                                      : v4_planned_mode_;
    shrink_stream_wave = is_int_bank ? (std::getenv("ORT_QMOE_SHARED_STREAM_WAVE") == nullptr &&
                                        !info.GetAttr<int64_t>("stream_wave", &explicit_attr).IsOK())
                                     : v4_planned_mode_;
    stream_promotions_ = deterministic_replay_ ? 0 : std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_PROMOTIONS", 0), 0, 64);
    stream_gpu_limit_ = (v4_planned_mode_ || is_int_bank)
                            ? shared_gpu_limit_
                            : (static_cast<size_t>(std::max(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_GPU_MIB", 1024), 1)) << 20);
    stream_pinned_limit_ = (v4_planned_mode_ || is_int_bank)
                               ? shared_pinned_limit_
                               : std::max(shared_pinned_limit_,
                                          static_cast<size_t>(std::max(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_PINNED_MIB", 160), 1)) << 20);
  }
  if ((v4_planned_mode_ || is_int_bank) && stream_rows_ > 0) {
    const bool has_res = resident_slots_ > 0;
    const bool has_b2 = (nvfp4_fc2_b_ != nullptr) || InputExists(info, 7);
    auto estimate_working_bytes = [&](int rows_cap, int wave_cap, bool is_streaming,
                                      size_t& out_gpu_bytes, size_t& out_host_bytes) {
      constexpr size_t kElemBytes = sizeof(uint16_t);
      const int r_cap = SafeInt<int>(rows_cap) * static_cast<int>(k_);
      const int r_slots = std::max(r_cap, kGroupedMoeMinRows);
      const size_t r_bytes = SafeInt<size_t>(r_slots) * sizeof(int);
      const int c_row_cap = is_streaming ? std::min(r_cap, (stream_min_rows_ - 1) * num_experts_) : r_cap;
      const size_t contrib_bytes = SafeInt<size_t>(r_cap) * hidden_size_ * kElemBytes;
      const size_t c_row_bytes = SafeInt<size_t>(std::max(c_row_cap, 1)) * hidden_size_ * kElemBytes;
      const size_t res_row_bytes = SafeInt<size_t>(r_slots) * hidden_size_ * kElemBytes;
      const size_t inter_bytes = SafeInt<size_t>(r_slots) * inter_size_ * kElemBytes;
      const int waves_max = is_streaming ? ((num_experts_ + wave_cap - 1) / wave_cap) : 0;
      const size_t meta_bytes =
          is_streaming
              ? static_cast<size_t>(SafeInt<size_t>(r_slots + waves_max * kGroupedMoeMinRows) * sizeof(int))
              : size_t{0};
      size_t g_bytes = 0;
      for (int i = 0; i < 4; ++i) static_cast<void>(AddSlab(r_bytes, g_bytes));
      static_cast<void>(AddSlab(contrib_bytes, g_bytes));
      if (has_b2) static_cast<void>(AddSlab(contrib_bytes, g_bytes));
      if (has_res) {
        static_cast<void>(AddSlab(r_bytes, g_bytes));
        static_cast<void>(AddSlab(r_bytes, g_bytes));
      }
      if (has_res || is_streaming) static_cast<void>(AddSlab(r_bytes, g_bytes));
      if (has_res) static_cast<void>(AddSlab(r_bytes, g_bytes));
      if (has_res || is_streaming) {
        static_cast<void>(AddSlab(res_row_bytes, g_bytes));
        static_cast<void>(AddSlab(res_row_bytes, g_bytes));
        static_cast<void>(AddSlab(inter_bytes, g_bytes));
        static_cast<void>(AddSlab(is_streaming ? c_row_bytes : contrib_bytes, g_bytes));
      }
      if (is_streaming) {
        static_cast<void>(AddSlab(meta_bytes, g_bytes));
        static_cast<void>(AddSlab(meta_bytes, g_bytes));
      }
      size_t landing_bytes = 0;
      if (is_streaming) {
        for (int b = 0; b < 2; ++b) {
          for (size_t bank = 0; bank < resident_bank_bytes_.size(); ++bank) {
            static_cast<void>(AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * wave_cap, landing_bytes));
          }
        }
      }
      size_t h_bytes = 0;
      static_cast<void>(AddSlab(r_bytes, h_bytes));
      static_cast<void>(AddSlab(rows_cap, h_bytes));
      static_cast<void>(AddSlab(SafeInt<size_t>(rows_cap) * hidden_size_ * kElemBytes, h_bytes));
      static_cast<void>(AddSlab(is_streaming ? c_row_bytes : contrib_bytes, h_bytes));
      if (has_res) {
        static_cast<void>(AddSlab(r_bytes, h_bytes));
        static_cast<void>(AddSlab(r_bytes, h_bytes));
      }
      if (has_res || is_streaming) static_cast<void>(AddSlab(r_bytes, h_bytes));
      if (is_streaming) {
        static_cast<void>(AddSlab(meta_bytes, h_bytes));
        static_cast<void>(AddSlab(meta_bytes, h_bytes));
        if (int4_bank_mode_) {
          const size_t wave_scale_bytes =
              static_cast<size_t>(SafeInt<size_t>(wave_cap) * (resident_bank_bytes_[2] + resident_bank_bytes_[3]));
          static_cast<void>(AddSlab(wave_scale_bytes * 2, h_bytes));
        }
      }
      out_gpu_bytes = g_bytes + landing_bytes;
      out_host_bytes = h_bytes;
    };
    size_t est_gpu = 0, est_host = 0;
    estimate_working_bytes(max_sync_tile_tokens_, 1, /*is_streaming=*/false, est_gpu, est_host);
    while (max_sync_tile_tokens_ > 1 && (est_gpu > shared_gpu_limit_ || est_host > shared_pinned_limit_)) {
      max_sync_tile_tokens_ = std::max(1, max_sync_tile_tokens_ / 2);
      estimate_working_bytes(max_sync_tile_tokens_, 1, /*is_streaming=*/false, est_gpu, est_host);
    }
    max_routes_ = SafeInt<int>(std::max(max_sync_tile_tokens_, async_max_tokens_)) * k_;
  }
  if (async_) {
    async_aux_ = resident_slots_ > 0 && ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_AUX_STREAM", 1) == 1;
    async_work_ = std::make_unique<CpuWork>(group_calls_, num_experts_, hidden_size_, inter_size_);
  }

  for (const Tensor* t : {nvfp4_fc1_w_, nvfp4_fc2_w_, nvfp4_fc1_s_, nvfp4_fc2_s_,
                          nvfp4_fc1_b_, nvfp4_fc2_b_, nvfp4_fc1_g_, nvfp4_fc2_g_, expert_blocks_}) {
    if (t != nullptr && t->Location().device.Type() == OrtDevice::CPU && t->SizeInBytes() > 0) {
      static_cast<void>(onnxruntime::moe_offload::PromoteFileMappingToSharedReadOnly(
          t->DataRaw(), t->SizeInBytes()));
    }
  }
  if (host_cache_bytes_ > 0) InitializeBoundedHostCache();

  if (int4_bank_mode_ && ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_INT4_PREFILL_GEMM", 1) == 1) {
    if (is_bf16_) {
      runner_ = std::make_unique<ck::CutlassMoeFCRunner<__nv_bfloat16, cutlass::uint4b_t, __nv_bfloat16>>(
          sm_, activation_type_, false, false);
    } else {
      runner_ = std::make_unique<ck::CutlassMoeFCRunner<half, cutlass::uint4b_t, half>>(
          sm_, activation_type_, false, false);
    }
    const auto tactics = runner_->getTactics();
    if (!tactics.empty()) {
      using onnxruntime::llm::cutlass_extensions::CutlassGemmConfig;
      using onnxruntime::llm::cutlass_extensions::CutlassTileConfig;
      auto find_ampere = [&](CutlassTileConfig tile) -> std::optional<CutlassGemmConfig> {
        std::optional<CutlassGemmConfig> best;
        for (const auto& t : tactics) {
#if defined(ORT_QUICK_BUILD)
          if (t.stages != 4) continue;
#endif
          if (!t.is_tma_warp_specialized && t.sm_version < 90 && t.tile_config_sm80 == tile &&
              (!best.has_value() || t.stages >= best->stages)) {
            best = t;
          }
        }
        return best;
      };
      std::optional<CutlassGemmConfig> chosen =
          find_ampere(CutlassTileConfig::CtaShape64x128x64_WarpShape64x32x64);
      if (!chosen) {
        chosen = find_ampere(CutlassTileConfig::CtaShape32x128x64_WarpShape32x32x64);
      }
      if (!chosen) {
        chosen = tactics[0];
      }
      runner_->setTactic(chosen, chosen);
    } else {
      runner_.reset();
    }
  }

  relu2_dense_group_ = relu2_mode_ ? std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_RELU2_DENSE_GROUP", 16), 0, 256) : 0;
  relu2_dense_min_routes_ = std::max(1, ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_RELU2_DENSE_MIN_ROUTES", 256));
  if (relu2_dense_group_ > 0) {
    if (is_bf16_) {
      relu2_dense_runner_ = std::make_unique<ck::CutlassMoeFCRunner<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>>(
          sm_, activation_type_, false, false);
    } else {
      relu2_dense_runner_ = std::make_unique<ck::CutlassMoeFCRunner<half, half, half>>(sm_, activation_type_, false, false);
    }
    using onnxruntime::llm::cutlass_extensions::CutlassGemmConfig;
    using onnxruntime::llm::cutlass_extensions::CutlassTileConfig;
    const auto tactics = relu2_dense_runner_->getTactics();
    int device = 0;
    int smem_optin = 0;
    static_cast<void>(cudaGetDevice(&device));
    static_cast<void>(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    std::optional<CutlassGemmConfig> chosen;
    // 16-bit A/B tiles: (M + N) * K * 2 bytes per stage must fit the opt-in shared memory (99 KB on SM12x).
    for (const auto& [tile, tile_mn] : {std::pair{CutlassTileConfig::CtaShape128x128x64_WarpShape64x32x64, 256},
                                        std::pair{CutlassTileConfig::CtaShape64x128x64_WarpShape32x64x64, 192}}) {
      for (const auto& t : tactics) {
        const int stage_bytes = tile_mn * 64 * 2;
        if (!t.is_tma_warp_specialized && t.sm_version < 90 && t.tile_config_sm80 == tile &&
            (smem_optin <= 0 || t.stages * stage_bytes <= smem_optin) &&
            (!chosen.has_value() || t.stages >= chosen->stages)) {
          chosen = t;
        }
      }
      if (chosen) break;
    }
    if (chosen) {
      relu2_dense_runner_->setTactic(chosen, chosen);
    } else {
      relu2_dense_runner_.reset();
      relu2_dense_group_ = 0;
    }
  }

#if defined(__linux__)
  const bool is_planned_follower = (v4_planned_mode_ && v4_plan_.shared_weight_primary_layer >= 0);
  const int default_pin_experts = (!is_planned_follower && host_cache_bytes_ == 0 && min_resident_slots < num_experts_) ? 1 : 0;
#else
  const int default_pin_experts = 0;
#endif
  if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_PIN_EXPERTS", default_pin_experts) == 1) {
    auto pinned_budget = GetCudaHostPinnedMemoryBudget();
    size_t pinned_accum = 0;
    auto try_register = [this, &pinned_budget, &pinned_accum](const Tensor* t) {
      // Only register large (>= 1 MiB) tensors so small tensors sharing a 4 KiB OS page are never double-registered.
      if (!t || !t->DataRaw() || t->SizeInBytes() < (size_t{1} << 20)) return;
      if (v4_planned_mode_ && v4_policy_.pinned_bytes_explicit &&
          pinned_accum + t->SizeInBytes() > shared_pinned_limit_) {
        return;
      }
      for (const void* existing : registered_host_ptrs_) {
        if (existing == t->DataRaw()) return;
      }
      const bool first_owner = !pinned_budget || pinned_budget->RegisterHostRange(t->DataRaw(), t->SizeInBytes());
      if (!first_owner) {
        registered_host_ptrs_.push_back(t->DataRaw());
        experts_registered_ = true;
        pinned_accum += t->SizeInBytes();
        return;
      }
      cudaError_t reg_err = cudaHostRegister(
          const_cast<void*>(t->DataRaw()), t->SizeInBytes(),
          cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly);
      if (reg_err != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        reg_err = cudaHostRegister(
            const_cast<void*>(t->DataRaw()), t->SizeInBytes(),
            cudaHostRegisterPortable | cudaHostRegisterReadOnly);
      }
      if (reg_err == cudaSuccess) {
        registered_host_ptrs_.push_back(t->DataRaw());
        experts_registered_ = true;
        pinned_accum += t->SizeInBytes();
      } else {
        if (pinned_budget) static_cast<void>(pinned_budget->UnregisterHostRange(t->DataRaw(), true));
        static_cast<void>(cudaGetLastError());
      }
    };
    if (expert_blocks_) {
      try_register(expert_blocks_);
    } else {
      for (const Tensor* t : {nvfp4_fc1_w_, nvfp4_fc1_s_, nvfp4_fc2_w_, nvfp4_fc2_s_}) {
        try_register(t);
      }
    }
    // A single registered bank does not make every bank a valid pinned DMA source.
    const auto is_registered = [this](const Tensor* t) {
      return t != nullptr && std::find(registered_host_ptrs_.begin(), registered_host_ptrs_.end(), t->DataRaw()) !=
                                 registered_host_ptrs_.end();
    };
    all_expert_banks_registered_ =
        expert_blocks_ ? is_registered(expert_blocks_)
                       : (is_registered(nvfp4_fc1_w_) && is_registered(nvfp4_fc1_s_) &&
                          is_registered(nvfp4_fc2_w_) && is_registered(nvfp4_fc2_s_));
  }

  // A 64-byte line of a relu2 N-packed row holds 128 columns: FC1 tasks take whole lines, FC2 tasks half lines so its
  // fewer columns still spread over the pool.
  const int default_fc1_cols =
      relu2_mode_ ? 128 : ((int2_bank_mode_ || (is_int_bank && 2 * inter_size_ > 1024)) ? 128 : 64);
  const int default_fc2_cols = relu2_mode_ ? 64 : 128;
  fc1_cols_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_FC1_COLS", default_fc1_cols), 32, 1024) / 32 * 32;
  fc2_cols_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_FC2_COLS", default_fc2_cols), 32, 1024) / 32 * 32;
  cpu_timing_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_TIMING", 0) == 1;
  int3_tc_min_routes_ = ReadCudaSessionOption(info, kOrtSessionOptionsCudaQmoeInt3TcMinRoutes,
                                              "ORT_QMOE_INT3_TC_MIN_ROUTES", 33, 1, std::numeric_limits<int>::max());
  moe_tc_min_rows_ = ReadCudaSessionOption(info, kOrtSessionOptionsCudaMoeGemvTcMinRows,
                                           "ORT_MOE_GEMV_TC_MIN_ROWS", 33, 1, std::numeric_limits<int>::max());
  if (ReadCudaSessionOption(info, kOrtSessionOptionsCudaDisableQmoeInt3Tc,
                            "ORT_DISABLE_QMOE_INT3_TC", 0, 0, 1) != 0) {
    int3_tc_min_routes_ = 0;
  }
  if (ReadCudaSessionOption(info, kOrtSessionOptionsCudaDisableMoeGemvTc,
                            "ORT_DISABLE_MOE_GEMV_TC", 0, 0, 1) != 0) {
    moe_tc_min_rows_ = 0;
  }
  const auto configured_disable_int3_tc_prefill =
      info.GetConfigOptions().GetConfigEntry("ep.cuda.qmoe_disable_int3_tensorcore_prefill");
  if (configured_disable_int3_tc_prefill.has_value()) {
    ORT_ENFORCE(*configured_disable_int3_tc_prefill == "0" || *configured_disable_int3_tc_prefill == "1",
                "ep.cuda.qmoe_disable_int3_tensorcore_prefill must be '0' or '1', got '",
                *configured_disable_int3_tc_prefill, "'.");
    disable_int3_tc_prefill_ = *configured_disable_int3_tc_prefill == "1";
  } else {
    disable_int3_tc_prefill_ =
        onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_DISABLE_INT3_TENSORCORE_PREFILL", 0) != 0;
  }

  if (v4_planned_mode_ && v4_plan_.shared_weight_primary_layer >= 0) {
    resident_promotions_ = 0;
    resident_log_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_LOG", 0) == 1;
    const uint8_t* fc1_w_ptr = nvfp4_fc1_w_ ? static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) : nullptr;
    const QMoEHostBankSignature my_sig = BuildHostBankSignature();
    shared_primary_cache_ = SharedLayerCache::FindMatching(
        device_id_, v4_plan_.shared_weight_primary_layer, num_experts_, hidden_size_, inter_size_,
        fc1_w_ptr, session_controller_.get(), &my_sig, &resident_bank_bytes_);
    ORT_ENFORCE(shared_primary_cache_ != nullptr && shared_primary_cache_->owner != nullptr,
                "QMoEOffload shared-weight follower layer ", layer_index_,
                " failed to locate primary layer cache ", v4_plan_.shared_weight_primary_layer, ".");
    SharedLayerCache::RegisterForLayer(layer_index_, shared_primary_cache_);
    resident_slots_ = shared_primary_cache_->resident_slots;
    base_resident_slots_ = resident_slots_;
    core_resident_slots_ = shared_primary_cache_->owner->core_resident_slots_;
    max_resident_slots_ = shared_primary_cache_->owner->max_resident_slots_;
    physical_slots_ = shared_primary_cache_->physical_slots;
    max_physical_slots_ = shared_primary_cache_->owner->max_physical_slots_;
    spare_slots_ = std::max(0, physical_slots_ - resident_slots_ - dummy_slots_);
    resident_bank_offsets_ = shared_primary_cache_->bank_offsets;
    resident_slab_bytes_ = shared_primary_cache_->owner->resident_slab_bytes_;
    if (nvfp4_mode_ && !mxfp4_mode_ && !int4_bank_mode_ && !int3_bank_mode_ &&
        nvfp4_fc1_w_ && nvfp4_fc1_s_ && nvfp4_fc2_w_ && nvfp4_fc2_s_) {
      const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
      const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
      RegisterQMoEDenseLayerHostWeights(
          device_id_, layer_index_, num_experts_, hidden_size_, inter_size_,
          static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
          static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
          fc1_g_base,
          static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
          static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()),
          fc2_g_base);
    }
  } else if (resident_slots_ > 0) {
    if (v4_planned_mode_) {
      resident_promotions_ =
          (!deterministic_replay_ && v4_plan_.enable_background_promotion && spare_slots_ > 0)
              ? std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_PROMOTIONS", 2), 0, 64)
              : 0;
    } else {
#if defined(_WIN32)
      const int default_res_promos = (host_cache_bytes_ > 0 && allow_cuda_graph_) ? 8 : 0;
#else
      const int default_res_promos = allow_cuda_graph_ ? 8 : 0;
#endif
      resident_promotions_ = deterministic_replay_ ? 0 : std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_PROMOTIONS", default_res_promos), 0, 64);
    }
    if (resident_promotions_ == 0 && stream_promotions_ == 0) {
      spare_slots_ = 0;
      physical_slots_ = resident_slots_ + spare_slots_ + dummy_slots_;
      max_physical_slots_ = physical_slots_;
    }
    resident_decay_routes_ = std::max(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_DECAY_ROUTES", 1024), 1);
    resident_phase_scores_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_PHASE_SCORES", 0) == 1;
    resident_margin_percent_ = std::clamp(
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_MARGIN_PERCENT", 115), 100, 10000);
    marginal_row_weight_ = static_cast<float>(std::clamp(
                               ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_MARGINAL_ROW_WEIGHT_PCT", 80), 0, 100)) /
                           100.0f;
    presence_ema_weight_ = static_cast<float>(std::clamp(
                               ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PRESENCE_EMA_WEIGHT_PCT", 200), 0, 10000)) /
                           100.0f;
    step_promo_budget_ = std::clamp(
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STEP_PROMOTION_BUDGET", 6), 0, 256);
    step_promo_bytes_ = static_cast<size_t>(std::clamp(
                            ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STEP_PROMOTION_MIB", 16), 0, 4096))
                        << 20;
    if (resident_promotions_ > 0 && !all_expert_banks_registered_ && !host_complement_mode_ &&
        !(file_expert_store_.IsInitialized() && host_cache_mapped_) &&
        !(v4_planned_mode_ && v4_policy_.pinned_bytes_explicit)) {
      if (!promo_budget_retained_) {
        SessionPromotionBudget::Instance().Retain(session_controller_.get());
        promo_budget_retained_ = true;
      }
      size_t single_promo_bytes = 0;
      for (size_t b : resident_bank_bytes_) {
        single_promo_bytes += (b + 255u) & ~size_t{255u};
      }
      const size_t aligned_promo = (single_promo_bytes + 4095u) & ~size_t{4095u};
      const size_t init_bounce_bytes = std::min(
          step_promo_bytes_,
          std::min(shared_pinned_limit_ / 8,
                   static_cast<size_t>(std::max(1, step_promo_budget_)) * aligned_promo));
      SessionPromotionBudget::Instance().EnsureBounceAllocated(
          session_controller_.get(), init_bounce_bytes,
          session_controller_ ? session_controller_->PinnedBudget() : nullptr);
    }
    resident_log_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_LOG", 0) == 1;

    if (v4_planned_mode_ && core_resident_slots_ < resident_slots_ && nvfp4_fc1_b_ == nullptr) {
      vmm_resident_slab_ = onnxruntime::cuda::CudaVmmMultiBankBuffer::TryCreate(
          device_id_, resident_bank_bytes_.data(), resident_bank_bytes_.size(), physical_slots_,
          core_resident_slots_ + spare_slots_ + dummy_slots_,
          session_controller_ ? session_controller_->BudgetAccount() : nullptr);
    }
    if (vmm_resident_slab_) {
      for (size_t bank = 0; bank < resident_bank_bytes_.size(); ++bank) {
        resident_bank_offsets_[bank] = vmm_resident_slab_->BankOffset(bank);
      }
      resident_slab_bytes_ = vmm_resident_slab_->MaxMappedBytes();
      resident_slab_ = ResidentSlab(vmm_resident_slab_->BasePtr(), [](uint8_t*) {});
    } else {
      core_resident_slots_ = resident_slots_;
      size_t slab_bytes = 0;
      for (size_t bank = 0; bank < resident_bank_bytes_.size(); ++bank) {
        resident_bank_offsets_[bank] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * physical_slots_, slab_bytes);
      }
      resident_slab_bytes_ = slab_bytes;
      resident_slab_ = AllocateReservedDeviceSlab(slab_bytes);
    }
    if (nvfp4_fc1_b_ != nullptr) {
      resident_fc1_bias_bytes_ = SafeInt<size_t>(physical_slots_) * 2 * inter_size_ * sizeof(uint16_t);
      resident_fc1_bias_slab_ = AllocateReservedDeviceSlab(resident_fc1_bias_bytes_);
      ORT_ENFORCE(resident_fc1_bias_slab_ != nullptr, "QMoEOffload failed to allocate resident FC1 bias slab.");
    }
    // Double-buffered device slot table: 2 epochs * num_experts_ (v3 Section 7.5 / F3).
    slot_table_dev_ = GetTransientScratchBuffer<uint8_t>(SafeInt<size_t>(2) * num_experts_ * sizeof(int));
    ORT_ENFORCE(resident_slab_ != nullptr && slot_table_dev_ != nullptr,
                "QMoEOffload NVFP4 failed to allocate resident slab of ", resident_slab_bytes_, " bytes.");
    slot_expert_.assign(physical_slots_, -1);
    expert_slot_.assign(num_experts_, -1);
    file_store_expert_slot_.assign(num_experts_, -1);
    expert_score_.assign(num_experts_, 0.0f);
    expert_presence_ema_.assign(num_experts_, 0.0f);
    if (resident_phase_scores_) decode_score_.assign(num_experts_, 0.0f);
    CUDA_CALL_THROW(cudaMemcpy(CurrentSlotTableDev() + num_experts_, file_store_expert_slot_.data(),
                               SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));

    if (v4_planned_mode_) {
      initial_experts_.resize(base_resident_slots_);
      for (int slot = 0; slot < base_resident_slots_; ++slot) {
        initial_experts_[slot] = (static_cast<size_t>(slot) < v4_plan_.initial_resident_experts.size())
                                     ? static_cast<int>(v4_plan_.initial_resident_experts[slot])
                                     : slot;
      }
      ranked_experts_.assign(v4_plan_.ranked_experts.begin(), v4_plan_.ranked_experts.end());
      if (ranked_experts_.size() < static_cast<size_t>(num_experts_)) {
        std::vector<uint8_t> seen_rank(static_cast<size_t>(num_experts_), 0);
        for (int e : ranked_experts_) {
          if (e >= 0 && e < num_experts_) seen_rank[static_cast<size_t>(e)] = 1;
        }
        for (int e = 0; e < num_experts_; ++e) {
          if (!seen_rank[static_cast<size_t>(e)]) ranked_experts_.push_back(e);
        }
      }
    } else {
      // Pre-populate initial resident slots [0, base_resident_slots_) from profile-seeded initial_experts or 0..C_base-1.
      std::vector<int64_t> initial_experts = info.GetAttrsOrDefault<int64_t>("initial_experts");
      initial_experts_.resize(base_resident_slots_);
      for (int slot = 0; slot < base_resident_slots_; ++slot) {
        initial_experts_[slot] = (static_cast<size_t>(slot) < initial_experts.size())
                                     ? static_cast<int>(initial_experts[slot])
                                     : slot;
      }
      ranked_experts_.clear();
      ranked_experts_.reserve(num_experts_);
      std::vector<uint8_t> seen_rank(static_cast<size_t>(num_experts_), 0);
      for (int64_t e64 : initial_experts) {
        const int e = static_cast<int>(e64);
        if (e >= 0 && e < num_experts_ && !seen_rank[static_cast<size_t>(e)]) {
          seen_rank[static_cast<size_t>(e)] = 1;
          ranked_experts_.push_back(e);
        }
      }
      if (ranked_experts_.size() < static_cast<size_t>(num_experts_) &&
          ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_USE_EXPERT_PROFILE", 1) == 1) {
        std::string prof_path = ParseEnvironmentVariableWithDefault<std::string>("ORT_QMOE_EXPERT_PROFILE", "");
        if (!prof_path.empty()) {
          std::ifstream pf(prof_path, std::ios::binary);
          uint32_t hdr[6]{};
          if (pf && pf.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
            const uint32_t magic = hdr[0], ver = hdr[1], n_layers = hdr[2], n_exp = hdr[3], n_ranked = hdr[5];
            if (magic == 0x50525453u && ver == 1u && static_cast<int>(n_exp) == num_experts_ &&
                layer_index_ >= 0 && layer_index_ < static_cast<int64_t>(n_layers) &&
                n_ranked <= n_layers * n_exp) {
              std::vector<uint16_t> pairs(static_cast<size_t>(n_ranked) * 2);
              if (pf.read(reinterpret_cast<char*>(pairs.data()), static_cast<std::streamsize>(pairs.size() * sizeof(uint16_t)))) {
                for (uint32_t i = 0; i < n_ranked; ++i) {
                  const int l_id = static_cast<int>(pairs[static_cast<size_t>(i) * 2]);
                  const int e_id = static_cast<int>(pairs[static_cast<size_t>(i) * 2 + 1]);
                  if (l_id == static_cast<int>(layer_index_) && e_id >= 0 && e_id < num_experts_ &&
                      !seen_rank[static_cast<size_t>(e_id)]) {
                    seen_rank[static_cast<size_t>(e_id)] = 1;
                    ranked_experts_.push_back(e_id);
                  }
                }
              }
            }
          }
        }
      }
      for (int e = 0; e < num_experts_; ++e) {
        if (!seen_rank[static_cast<size_t>(e)]) {
          seen_rank[static_cast<size_t>(e)] = 1;
          ranked_experts_.push_back(e);
        }
      }
    }
    if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_PREPOPULATE", 1) == 1) {
      const float init_ema = static_cast<float>(k_) / static_cast<float>(std::max(1, num_experts_));
      std::vector<int> init_slot_ids(base_resident_slots_);
      for (int idx = 0; idx < base_resident_slots_; ++idx) {
        const int expert = initial_experts_[idx];
        // When VMM elastic tail is active (core_resident_slots_ < base_resident_slots_), keep spare_slots_ between
        // core and elastic tail so unmapping tail pages never touches online promotion spare slots.
        const int phys_slot = (vmm_resident_slab_ && idx >= core_resident_slots_) ? (idx + spare_slots_) : idx;
        ORT_ENFORCE(expert >= 0 && expert < num_experts_ && expert_slot_[expert] < 0 && phys_slot < physical_slots_,
                    "QMoEOffload invalid or duplicate initial_experts entry ", expert, " at slot ", phys_slot, ".");
        init_slot_ids[idx] = phys_slot;
        slot_expert_[phys_slot] = expert;
        expert_slot_[expert] = phys_slot;
        const float prior =
            2.5f + 5.5f * (static_cast<float>(base_resident_slots_ - idx) /
                           static_cast<float>(std::max(1, base_resident_slots_)));
        expert_score_[expert] = prior;
        expert_presence_ema_[expert] = init_ema;
        if (resident_phase_scores_) decode_score_[expert] = prior;
      }
      BatchCopyExpertsToResidentSlots(initial_experts_.data(), init_slot_ids.data(), base_resident_slots_, nullptr);
      CUDA_CALL_THROW(cudaMemcpy(CurrentSlotTableDev(), expert_slot_.data(),
                                 SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));
      slot_table_dirty_ = false;
      if (relu2_mode_ && async_) {
        LockCpuExpertPages(nullptr, 0);
      }
    } else {
      CUDA_CALL_THROW(cudaMemcpy(CurrentSlotTableDev(), expert_slot_.data(),
                                 SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));
      slot_table_dirty_ = false;
    }

    // Populate optional multi-peer GPU (`v4_plan_.peers`, up to 7 peer GPUs = 8 GPUs total) resident slabs & workspaces.
    peer_expert_slot_.assign(num_experts_, -1);
    peer_devices_.clear();
    peer_device_id_ = -1;
    peer_resident_slots_ = 0;
    // Relu2 has no peer decode/prefill kernel, so its experts stay on the local device or host.
    if (v4_planned_mode_ && !relu2_mode_) {
      std::vector<onnxruntime::moe_offload::MoeNodeExecutionPlan::PeerDevicePlan> eff_peers = v4_plan_.peers;
      if (eff_peers.size() > onnxruntime::moe_offload::kMaxPeerMoeDevices) {
        eff_peers.resize(onnxruntime::moe_offload::kMaxPeerMoeDevices);
      }

      int prev_dev = -1;
      const bool have_prev_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      auto restore_guard = gsl::finally([prev_dev, have_prev_dev]() {
        if (have_prev_dev) static_cast<void>(cudaSetDevice(prev_dev));
      });

      for (const auto& pplan : eff_peers) {
        if (pplan.device_id < 0 || pplan.resident_slots <= 0 || pplan.initial_resident_experts.empty()) continue;
        const int p_idx = static_cast<int>(peer_devices_.size());
        PeerDeviceRuntime prt;
        prt.device_id = pplan.device_id;
        prt.local_expert_slot.assign(static_cast<size_t>(num_experts_), -1);
        prt.slot_expert.reserve(static_cast<size_t>(pplan.resident_slots));
        for (int32_t exp32 : pplan.initial_resident_experts) {
          if (static_cast<int>(prt.slot_expert.size()) >= pplan.resident_slots) break;
          const int exp = static_cast<int>(exp32);
          if (exp >= 0 && exp < num_experts_ && expert_slot_[exp] < 0 && peer_expert_slot_[exp] < 0) {
            const int pslot = static_cast<int>(prt.slot_expert.size());
            prt.local_expert_slot[static_cast<size_t>(exp)] = pslot;
            peer_expert_slot_[exp] = onnxruntime::moe_offload::PackPeerDeviceSlot(p_idx, pslot);
            prt.slot_expert.push_back(exp);
          }
        }
        if (prt.slot_expert.empty()) continue;
        prt.resident_slots = static_cast<int>(prt.slot_expert.size());

        cudaDeviceProp peer_prop{};
        if (cudaGetDeviceProperties(&peer_prop, prt.device_id) == cudaSuccess) {
          prt.sm = peer_prop.major * 10 + peer_prop.minor;
        }
        CUDA_CALL_THROW(cudaSetDevice(prt.device_id));

        size_t peer_slab_bytes = 0;
        for (size_t b = 0; b < resident_bank_bytes_.size(); ++b) {
          prt.bank_offsets[b] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[b]) * prt.resident_slots, peer_slab_bytes);
        }
        CUDA_CALL_THROW(cudaMalloc(reinterpret_cast<void**>(&prt.resident_slab), peer_slab_bytes));
        if (nvfp4_fc1_b_ != nullptr) {
          const size_t pb1_bytes = SafeInt<size_t>(prt.resident_slots) * 2 * inter_size_ * sizeof(uint16_t);
          CUDA_CALL_THROW(cudaMalloc(reinterpret_cast<void**>(&prt.resident_fc1_bias_slab), pb1_bytes));
        }
        if (nvfp4_fc2_b_ != nullptr && nvfp4_fc2_b_->SizeInBytes() > 0) {
          CUDA_CALL_THROW(cudaMalloc(reinterpret_cast<void**>(&prt.fc2_bias_gpu), nvfp4_fc2_b_->SizeInBytes()));
          CUDA_CALL_THROW(cudaMemcpy(prt.fc2_bias_gpu, nvfp4_fc2_b_->DataRaw(), nvfp4_fc2_b_->SizeInBytes(),
                                     cudaMemcpyHostToDevice));
        }
        CUDA_CALL_THROW(cudaMalloc(reinterpret_cast<void**>(&prt.d_slot_table_peer),
                                   SafeInt<size_t>(num_experts_) * sizeof(int)));
        CUDA_CALL_THROW(cudaMemcpy(prt.d_slot_table_peer, prt.local_expert_slot.data(),
                                   SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));

#if defined(_WIN32)
        MEMORY_PRIORITY_INFORMATION orig_prio{};
        const bool had_prio = (GetThreadInformation(GetCurrentThread(), ThreadMemoryPriority,
                                                    &orig_prio, sizeof(orig_prio)) != FALSE);
        MEMORY_PRIORITY_INFORMATION low_prio{};
        low_prio.MemoryPriority = MEMORY_PRIORITY_VERY_LOW;
        static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &low_prio, sizeof(low_prio)));
#endif
        for (int ps = 0; ps < prt.resident_slots; ++ps) {
          CopyExpertToTargetSlab(prt.resident_slab, prt.bank_offsets, prt.resident_fc1_bias_slab,
                                 prt.resident_slots, prt.slot_expert[static_cast<size_t>(ps)], ps, nullptr,
                                 /*evict_host_cache=*/true);
        }
#if defined(_WIN32)
        if (had_prio) {
          static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority,
                                                 &orig_prio, sizeof(orig_prio)));
        }
#endif
        if (doorbell_enabled_) {
          prt.decode_ws_cap_rows = static_cast<size_t>(std::max(16, async_max_tokens_));
          const size_t cap_routes = SafeInt<size_t>(prt.decode_ws_cap_rows) * static_cast<size_t>(k_);
          size_t pws_bytes = 0;
          static_cast<void>(AddSlab(sizeof(uint64_t), pws_bytes));          // d_peer_last_seq
          static_cast<void>(AddSlab(sizeof(unsigned int), pws_bytes));      // d_peer_arrive
          static_cast<void>(AddSlab(cap_routes * sizeof(int), pws_bytes));  // d_peer_orig_indices
          static_cast<void>(AddSlab(cap_routes * sizeof(int), pws_bytes));  // d_peer_hit_ids
          static_cast<void>(AddSlab(cap_routes * sizeof(int), pws_bytes));  // d_peer_hit_compact
          static_cast<void>(AddSlab(cap_routes * sizeof(int), pws_bytes));  // d_peer_is_hit
          static_cast<void>(AddSlab(prt.decode_ws_cap_rows * hidden_size_ * sizeof(uint16_t), pws_bytes));
          static_cast<void>(AddSlab(cap_routes * inter_size_ * sizeof(uint16_t), pws_bytes));
          static_cast<void>(AddSlab(cap_routes * hidden_size_ * sizeof(uint16_t), pws_bytes));
          CUDA_CALL_THROW(cudaMalloc(reinterpret_cast<void**>(&prt.d_decode_ws), pws_bytes));
          CUDA_CALL_THROW(cudaMemset(prt.d_decode_ws, 0, pws_bytes));
        }
        peer_resident_slots_ += prt.resident_slots;
        peer_devices_.push_back(std::move(prt));
      }

      if (!peer_devices_.empty()) {
        peer_device_id_ = peer_devices_[0].device_id;
        if (have_prev_dev) CUDA_CALL_THROW(cudaSetDevice(prev_dev));
        CUDA_CALL_THROW(cudaMalloc(reinterpret_cast<void**>(&d_peer_slot_table_primary_),
                                   SafeInt<size_t>(num_experts_) * sizeof(int)));
        CUDA_CALL_THROW(cudaMemcpy(d_peer_slot_table_primary_, peer_expert_slot_.data(),
                                   SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));
      }
    }

    if (host_cache_bytes_ > 0 && ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_HOST_CACHE_PREWARM", 1) == 1) {
      std::vector<int32_t> cold_to_warm;
      const size_t target_warm = file_expert_store_.CacheSlots();
      cold_to_warm.reserve(target_warm);
      for (int e : ranked_experts_) {
        if (cold_to_warm.size() >= target_warm) break;
        if (expert_slot_[e] < 0 && (peer_expert_slot_.empty() || peer_expert_slot_[e] < 0)) {
          cold_to_warm.push_back(static_cast<int32_t>(e));
        }
      }
      if (!cold_to_warm.empty()) {
        auto warm_fn = [this, &cold_to_warm](ptrdiff_t idx) noexcept {
          qmoe_shared::ExpertBlockLease lease{};
          const int32_t e = cold_to_warm[static_cast<size_t>(idx)];
          if (file_expert_store_.AcquireReady(e, &lease)) {
            file_expert_store_.ReleaseLease(e);
          }
        };
        SharedSpinPool(cpu_threads_).ParallelFor(static_cast<ptrdiff_t>(cold_to_warm.size()), warm_fn, 1);
        // Touch from coldest to hottest so FileExpertStore's LRU victim order evicts the coldest expert first.
        for (size_t i = cold_to_warm.size(); i-- > 0;) {
          qmoe_shared::ExpertBlockLease lease{};
          if (file_expert_store_.TryAcquireCached(cold_to_warm[i], &lease)) {
            file_expert_store_.ReleaseLease(cold_to_warm[i]);
          }
        }
      }
      file_expert_store_.SnapshotExpertToSlot(file_store_expert_slot_.data(), num_experts_);
      CUDA_CALL_THROW(cudaMemcpy(CurrentSlotTableDev() + num_experts_, file_store_expert_slot_.data(),
                                 SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));
      host_slot_table_dirty_ = false;
      file_expert_store_.ResetStats();
    }

    int dev_id = device_id_;
    owned_layer_cache_ = std::make_shared<SharedLayerCache>();
    owned_layer_cache_->device_id = dev_id;
    owned_layer_cache_->layer_index = layer_index_;
    owned_layer_cache_->num_experts = num_experts_;
    owned_layer_cache_->hidden_size = hidden_size_;
    owned_layer_cache_->inter_size = inter_size_;
    owned_layer_cache_->resident_slots = resident_slots_;
    owned_layer_cache_->physical_slots = physical_slots_;
    owned_layer_cache_->bank_bytes = resident_bank_bytes_;
    owned_layer_cache_->bank_offsets = resident_bank_offsets_;
    owned_layer_cache_->slab_ptr = resident_slab_.get();
    owned_layer_cache_->slot_table_dev_ptr = CurrentSlotTableDev();
    owned_layer_cache_->expert_slot_ptr = &expert_slot_;
    owned_layer_cache_->owner = this;
    owned_layer_cache_->session_scope = session_controller_.get();
    owned_layer_cache_->fc1_w_id = nvfp4_fc1_w_ ? static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) : nullptr;
    owned_layer_cache_->host_sig = BuildHostBankSignature();
    if (host_cache_bytes_ > 0 && file_expert_store_.IsInitialized()) {
      owned_layer_cache_->file_store_ptr = &file_expert_store_;
      owned_layer_cache_->nvfp4_layout = nvfp4_layout_;
      owned_layer_cache_->host_cache_mapped = host_cache_mapped_;
      if (file_expert_store_.CacheBase() != nullptr) {
        owned_layer_cache_->host_slot_ptr = &file_store_expert_slot_;
      }
    }
    SharedLayerCache::Register(owned_layer_cache_);
#if defined(_WIN32)
    if (IsDirectMappedIntBank()) {
      std::lock_guard<std::mutex> lock(g_mapped_layers_mutex);
      g_mapped_layers[{session_controller_.get(), layer_index_}] = this;
    }
#endif
    static const bool stream_lookahead_enabled =
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_LOOKAHEAD", 1) != 0;
    if (stream_lookahead_enabled && session_controller_ && nvfp4_mode_) {
      stream_lookahead_ = QMoEStreamLookahead::ForScope(session_controller_.get());
      std::lock_guard<std::mutex> lock(g_stream_lookahead_mutex);
      g_stream_lookahead_layers[{session_controller_.get(), layer_index_}] = this;
    }
    if (nvfp4_mode_ && !mxfp4_mode_ && !int4_bank_mode_ && !int3_bank_mode_ &&
        nvfp4_fc1_w_ && nvfp4_fc1_s_ && nvfp4_fc2_w_ && nvfp4_fc2_s_) {
      const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
      const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
      RegisterQMoEDenseLayerHostWeights(
          dev_id, layer_index_, num_experts_, hidden_size_, inter_size_,
          static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
          static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
          fc1_g_base,
          static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
          static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()),
          fc2_g_base);
      if (!v4_planned_mode_) {
        prefill_qmoe_ = std::make_unique<QMoE>(info);
      }
    }
  } else if (v4_planned_mode_) {
    slot_table_dev_ = GetTransientScratchBuffer<uint8_t>(SafeInt<size_t>(2) * num_experts_ * sizeof(int));
    expert_slot_.assign(num_experts_, -1);
    file_store_expert_slot_.assign(num_experts_, -1);
    if (host_cache_bytes_ > 0 && file_expert_store_.IsInitialized()) {
      file_expert_store_.SnapshotExpertToSlot(file_store_expert_slot_.data(), num_experts_);
    }
    CUDA_CALL_THROW(cudaMemcpy(CurrentSlotTableDev(), expert_slot_.data(),
                               SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CALL_THROW(cudaMemcpy(CurrentSlotTableDev() + num_experts_, file_store_expert_slot_.data(),
                               SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));
    slot_table_dirty_ = false;
    host_slot_table_dirty_ = false;
    int dev_id = device_id_;
    owned_layer_cache_ = std::make_shared<SharedLayerCache>();
    owned_layer_cache_->device_id = dev_id;
    owned_layer_cache_->layer_index = layer_index_;
    owned_layer_cache_->num_experts = num_experts_;
    owned_layer_cache_->hidden_size = hidden_size_;
    owned_layer_cache_->inter_size = inter_size_;
    owned_layer_cache_->resident_slots = 0;
    owned_layer_cache_->physical_slots = 0;
    owned_layer_cache_->bank_bytes = resident_bank_bytes_;
    owned_layer_cache_->bank_offsets = resident_bank_offsets_;
    owned_layer_cache_->slab_ptr = nullptr;
    owned_layer_cache_->slot_table_dev_ptr = CurrentSlotTableDev();
    owned_layer_cache_->expert_slot_ptr = &expert_slot_;
    owned_layer_cache_->owner = this;
    owned_layer_cache_->session_scope = session_controller_.get();
    owned_layer_cache_->fc1_w_id = nvfp4_fc1_w_ ? static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) : nullptr;
    owned_layer_cache_->host_sig = BuildHostBankSignature();
    if (host_cache_bytes_ > 0 && file_expert_store_.IsInitialized()) {
      owned_layer_cache_->file_store_ptr = &file_expert_store_;
      owned_layer_cache_->nvfp4_layout = nvfp4_layout_;
      owned_layer_cache_->host_cache_mapped = host_cache_mapped_;
      if (file_expert_store_.CacheBase() != nullptr) {
        owned_layer_cache_->host_slot_ptr = &file_store_expert_slot_;
      }
    }
    SharedLayerCache::Register(owned_layer_cache_);
    if (nvfp4_mode_ && !mxfp4_mode_ && !int4_bank_mode_ && !int3_bank_mode_ &&
        nvfp4_fc1_w_ && nvfp4_fc1_s_ && nvfp4_fc2_w_ && nvfp4_fc2_s_) {
      const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
      const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
      RegisterQMoEDenseLayerHostWeights(
          dev_id, layer_index_, num_experts_, hidden_size_, inter_size_,
          static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
          static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
          fc1_g_base,
          static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
          static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()),
          fc2_g_base);
    }
  }

  if (!int3_bank_mode_ && stream_rows_ > 0 && (shrink_stream_tile_ || shrink_stream_wave)) {
    const StreamScratchShape shape{hidden_size_, inter_size_, num_experts_, static_cast<int>(k_), stream_min_rows_,
                                   nvfp4_fc2_b_ != nullptr, int4_bank_mode_, resident_bank_bytes_};
    const StreamTileWave requested{stream_rows_, stream_wave_};
    // Streaming serves calls above the synchronous tile, so stream_min_tokens_ is the smallest useful tile.
    const int tile_floor = is_int_bank ? std::min(stream_rows_, stream_min_tokens_) : 1;
    const StreamTileWave floors{shrink_stream_tile_ ? tile_floor : stream_rows_,
                                shrink_stream_wave ? 1 : stream_wave_};
    const StreamTileWave fitted =
        FitStreamTileAndWave(shape, requested, floors, shared_gpu_limit_, shared_pinned_limit_);
    const bool fitted_fits = StreamScratchFits(shape, fitted, shared_gpu_limit_, shared_pinned_limit_);
    if ((fitted.tile != requested.tile || fitted.wave != requested.wave) &&
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_LOG", 0) == 1) {
      std::fprintf(stderr, "QMoEOffload stream budget layer=%lld tile=%d->%d wave=%d->%d\n",
                   static_cast<long long>(layer_index_), requested.tile, fitted.tile, requested.wave, fitted.wave);
    }
    stream_rows_ = fitted.tile;
    stream_wave_ = fitted.wave;
    if (!is_int_bank && !cpu_disabled_streaming && !relu2_gpu_streaming && !fitted_fits) {
      stream_rows_ = 0;
    }
    prefill_chunk_tokens_ = static_cast<int>(
        info.GetAttrOrDefault<int64_t>("prefill_chunk_tokens",
                                       ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_CHUNK_TOKENS", stream_rows_)));
  }

  if (stream_rows_ > 0) {
    for (auto& offsets : stream_bank_offsets_) {
      for (size_t bank = 0; bank < offsets.size(); ++bank) {
        offsets[bank] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * stream_wave_, stream_landing_bytes_);
      }
    }
    if (nvfp4_fc1_b_ != nullptr) {
      const size_t wave_bias_bytes = SafeInt<size_t>(stream_wave_) * 2 * inter_size_ * sizeof(uint16_t);
      stream_fc1_bias_slab_[0] = AllocateReservedDeviceSlab(wave_bias_bytes);
      stream_fc1_bias_slab_[1] = AllocateReservedDeviceSlab(wave_bias_bytes);
      ORT_ENFORCE(stream_fc1_bias_slab_[0] != nullptr && stream_fc1_bias_slab_[1] != nullptr,
                  "QMoEOffload failed to allocate streaming FC1 bias slabs.");
    }
    stream_shared_ = session_controller_ ? session_controller_->LandingRing()
                                         : std::make_shared<onnxruntime::cuda::QMoESessionLandingRing>();
  }
  if (host_complement_mode_ && resident_slots_ > 0 && resident_slots_ < num_experts_) {
    InitializeComplementMode();
  }
  if (ssd_cache_slots_ > 0) {
    InitializeSsdStore();
  }
  // The prestaging buffer is page-locked at load, by the first eligible layer (see QMoEStreamLookahead::Allocate).
  if (stream_lookahead_ && StreamLookaheadEligible()) {
    stream_lookahead_->Allocate(StreamLookaheadBufferBytes(), device_id_, resident_bank_bytes_,
                                session_controller_ ? session_controller_->PinnedBudget() : nullptr,
                                session_controller_ ? session_controller_->BudgetAccount() : nullptr);
  }
}

void QMoEOffload::InitializeShared(const OpKernelInfo& info) {
  ORT_ENFORCE(host_cache_bytes_ == 0, "Bounded host cache currently requires NVFP4 bank initializers.");
  ORT_ENFORCE(info.GetAttrOrDefault<int64_t>("layout_version", -1) == 1 &&
                  info.GetAttrOrDefault<int64_t>("weights_prepacked", -1) == 1,
              "QMoEOffload shared mode requires layout_version=1 and weights_prepacked=1.");
  const auto layout_id = info.GetAttrOrDefault<std::string>("layout_id", qmoe_shared::kSharedLayoutId);
  ORT_ENFORCE(layout_id == qmoe_shared::kSharedLayoutId,
              "QMoEOffload INT4 shared mode requires layout_id='", qmoe_shared::kSharedLayoutId, "', got '", layout_id, "'.");

  int blk_slot = 21;
  if (v3_compact_shared_) {
    blk_slot = 2;
    for (int index = 5; index <= 25; ++index) {
      ORT_ENFORCE(!InputExists(info, index), "QMoEOffload v3 compact shared mode forbids input slot ", index, ".");
    }
  } else {
    for (int index = 2; index <= 20; ++index) {
      ORT_ENFORCE(!InputExists(info, index), "QMoEOffload shared and legacy expert inputs cannot be mixed.");
    }
    const bool optional_diag = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_OPTIONAL_DIAGNOSTICS", 0) == 1;
    ORT_ENFORCE(InputExists(info, 24) && (optional_diag || InputExists(info, 25)),
                "QMoEOffload shared mode requires fc2_bias and token_phase.");
    ORT_ENFORCE(!InputExists(info, 22) && !InputExists(info, 23),
                "QMoEOffload shared zero-cache checkpoint does not yet support resident slabs.");
  }

  const auto hidden = info.GetAttrOrDefault<int64_t>("hidden_size", 0);
  const auto inter = info.GetAttrOrDefault<int64_t>("inter_size", 0);
  layer_index_ = info.GetAttrOrDefault<int64_t>("layer_index", v3_compact_shared_ ? 0 : -1);
  ORT_ENFORCE(layer_index_ >= 0 && hidden <= std::numeric_limits<int>::max() &&
                  inter <= std::numeric_limits<int>::max() / 2 &&
                  qmoe_shared::MakeExpertBlockLayout(hidden, inter, &shared_layout_),
              "QMoEOffload shared mode has invalid dimensions or layer_index.");
  ORT_ENFORCE(info.TryGetConstantInput(blk_slot, &expert_blocks_) && expert_blocks_ &&
                  expert_blocks_->IsDataType<uint8_t>() &&
                  expert_blocks_->Location().device.Type() == OrtDevice::CPU &&
                  expert_blocks_->Location().device.MemType() == OrtDevice::MemType::DEFAULT &&
                  expert_blocks_->Shape().NumDimensions() == 2 &&
                  expert_blocks_->Shape()[0] > 0 &&
                  expert_blocks_->Shape()[0] <= std::numeric_limits<int>::max() &&
                  expert_blocks_->Shape()[1] == static_cast<int64_t>(shared_layout_.stride) &&
                  expert_store_.Initialize(expert_blocks_->DataRaw(), expert_blocks_->SizeInBytes(),
                                           expert_blocks_->Shape()[0], shared_layout_.stride, alignof(uint16_t)) &&
                  qmoe_shared::MakeExpertBlockLease(expert_blocks_->DataRaw(), expert_blocks_->SizeInBytes(),
                                                    alignof(uint16_t), &expert_lease_),
              "QMoEOffload expert_blocks must be immutable pageable CPU uint8 [E,stride].");
  expert_lease_ = expert_store_.FullStoreLease();
  num_experts_ = static_cast<int>(expert_blocks_->Shape()[0]);
  hidden_size_ = static_cast<int>(hidden);
  inter_size_ = static_cast<int>(inter);
  ORT_ENFORCE(k_ > 0 && k_ <= num_experts_, "QMoEOffload shared k must be in [1,E].");

  const int bias_slot = v3_compact_shared_ ? 3 : 24;
  if (InputExists(info, bias_slot)) {
    const Tensor* cpu_fc2_bias = nullptr;
    if (info.TryGetConstantInput(bias_slot, &cpu_fc2_bias) && cpu_fc2_bias != nullptr &&
        cpu_fc2_bias->Location().device.Type() == OrtDevice::CPU) {
      const size_t row_bytes = SafeInt<size_t>(hidden_size_) * sizeof(uint16_t);
      ORT_ENFORCE(cpu_fc2_bias->SizeInBytes() == SafeInt<size_t>(num_experts_) * row_bytes,
                  "QMoEOffload shared fc2_bias size mismatch.");
      // Validate that in-block fc2_bias either matches separate fc2_bias or is zeroed (v3 Section 6).
      const uint8_t* blk_base = expert_blocks_->Data<uint8_t>();
      const uint8_t* bias_base = static_cast<const uint8_t*>(cpu_fc2_bias->DataRaw());
      for (int e = 0; e < num_experts_; ++e) {
        const size_t blk_off = static_cast<size_t>(SafeInt<size_t>(e) * shared_layout_.stride);
        const size_t sep_off = static_cast<size_t>(SafeInt<size_t>(e) * row_bytes);
        const uint8_t* in_blk = blk_base + blk_off + shared_layout_.fc2_bias;
        const uint8_t* sep_row = bias_base + sep_off;
        if (std::memcmp(in_blk, sep_row, row_bytes) != 0) {
          bool all_zero = true;
          for (size_t b = 0; b < row_bytes; ++b) {
            if (in_blk[b] != 0) {
              all_zero = false;
              break;
            }
          }
          ORT_ENFORCE(all_zero,
                      "QMoEOffload shared in-block fc2_bias disagrees with separate fc2_bias input at expert ", e, ".");
        }
      }
      if (v3_compact_shared_) {
        fc2_bias_gpu_bytes_ = cpu_fc2_bias->SizeInBytes();
        fc2_bias_gpu_ = GetTransientScratchBuffer<uint8_t>(fc2_bias_gpu_bytes_);
        CUDA_CALL_THROW(cudaMemcpy(fc2_bias_gpu_.get(), cpu_fc2_bias->DataRaw(), fc2_bias_gpu_bytes_,
                                   cudaMemcpyHostToDevice));
      }
    }
  }

  deterministic_replay_ =
      info.GetAttrOrDefault<int64_t>("deterministic_replay",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_DETERMINISTIC_REPLAY", 0)) == 1;
  const auto tile = info.GetAttrOrDefault<int64_t>("token_tile_size", 32);
  const auto gpu_limit = info.GetAttrOrDefault<int64_t>("gpu_working_bytes", int64_t{64} << 20);
  const auto pinned_limit = info.GetAttrOrDefault<int64_t>("pinned_staging_bytes", int64_t{8} << 20);
  ORT_ENFORCE(tile > 0 && tile <= std::numeric_limits<int>::max() && gpu_limit > 0 && pinned_limit > 0,
              "QMoEOffload shared tile and memory limits must be positive.");
  token_tile_size_ = static_cast<int>(tile);
  max_sync_tile_tokens_ = static_cast<int>(
      info.GetAttrOrDefault<int64_t>("max_sync_tile_tokens",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_MAX_SYNC_TILE_TOKENS", token_tile_size_)));
  async_max_tokens_ = static_cast<int>(
      info.GetAttrOrDefault<int64_t>("async_max_tokens",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_ASYNC_MAX_TOKENS", token_tile_size_)));
  stream_min_tokens_ = static_cast<int>(
      info.GetAttrOrDefault<int64_t>("stream_min_tokens",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_STREAM_MIN_TOKENS", token_tile_size_ + 1)));
  max_routes_ = SafeInt<int>(std::max(max_sync_tile_tokens_, async_max_tokens_)) * k_;
  ORT_ENFORCE(SafeInt<int64_t>(std::max(max_sync_tile_tokens_, async_max_tokens_)) * num_experts_ <= std::numeric_limits<int>::max(),
              "QMoEOffload shared tile routing exceeds integer limits.");
  shared_gpu_limit_ = static_cast<size_t>(gpu_limit);
  shared_pinned_limit_ = static_cast<size_t>(pinned_limit);

  const int default_res_slots = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_SLOTS", 0);
  resident_slots_ = std::clamp(
      static_cast<int>(info.GetAttrOrDefault<int64_t>("resident_slots", default_res_slots)), 0, num_experts_);
  spare_slots_ = std::clamp(
      static_cast<int>(info.GetAttrOrDefault<int64_t>("spare_slots",
                                                      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_SPARE_SLOTS", 0))),
      0, 16);
  if (resident_slots_ == 0 || resident_slots_ == num_experts_ || deterministic_replay_) spare_slots_ = 0;
  const bool use_dummy_slot = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_DUMMY_SLOT", 1) == 1;
  dummy_slots_ = (resident_slots_ > 0 && use_dummy_slot) ? 1 : 0;
  physical_slots_ = resident_slots_ + spare_slots_ + dummy_slots_;
  dummy_slot_index_ = dummy_slots_ > 0 ? (resident_slots_ + spare_slots_) : 0;
  last_cold_routes_.resize(num_experts_);
  expert_presence_ema_.assign(num_experts_, 0.0f);

  group_calls_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_GROUPED_CALLS", 1), 1, 64);
  async_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_ASYNC", 0) == 1;
  pool_task_batch_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_POOL_TASK_BATCH", 1);
  ORT_ENFORCE(pool_task_batch_ >= 1 && pool_task_batch_ <= 16,
              "ORT_QMOE_SHARED_POOL_TASK_BATCH must be in [1,16].");
  ORT_ENFORCE(pool_task_batch_ == 1 || async_,
              "ORT_QMOE_SHARED_POOL_TASK_BATCH>1 requires shared async CPU experts.");
  if (deterministic_replay_) pool_task_batch_ = 1;
  cpu_fp16_boundaries_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_FP16_BOUNDARIES", 0) == 1;
  unified_cpu_service_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_UNIFIED_CPU_SERVICE", 0) == 1;
  continuous_decay_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_CONTINUOUS_DECAY", 0) == 1;
  bg_promo_stream_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_BG_PROMO_STREAM", 1) == 1;
  stream_rows_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_ROWS", 0), 0, 8192);
  prefill_chunk_tokens_ = static_cast<int>(
      info.GetAttrOrDefault<int64_t>("prefill_chunk_tokens",
                                     ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_CHUNK_TOKENS", stream_rows_)));
  const int promotion_reuse = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_PROMOTION_REUSE", 0);
  ORT_ENFORCE(promotion_reuse == 0 || promotion_reuse == 1,
              "ORT_QMOE_SHARED_STREAM_PROMOTION_REUSE must be 0 or 1.");
  stream_promotion_reuse_ = !deterministic_replay_ && (promotion_reuse == 1);
  ORT_ENFORCE(promotion_reuse == 0 || stream_rows_ > 0,
              "ORT_QMOE_SHARED_STREAM_PROMOTION_REUSE=1 requires shared prefill streaming.");
  if (stream_rows_ > 0) {
    ORT_ENFORCE(stream_rows_ > token_tile_size_ && resident_slots_ > 0 &&
                    ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_PIN_EXPERTS", 0) == 1,
                "ORT_QMOE_SHARED_STREAM_ROWS needs a value above the token tile, resident slots and PIN_EXPERTS=1.");
    stream_min_rows_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_MIN_ROWS", 16), 1, 8192);
    stream_wave_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_WAVE", 32), 1, num_experts_);
    stream_promotions_ = deterministic_replay_ ? 0 : std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_PROMOTIONS", 16), 1, 64);
    stream_gpu_limit_ = static_cast<size_t>(std::max(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_GPU_MIB", 1024), 1)) << 20;
    stream_pinned_limit_ = static_cast<size_t>(std::max(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_STREAM_PINNED_MIB", 128), 1)) << 20;
  }
  if (async_) {
    ORT_ENFORCE(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_PINNED_REUSE", 0) == 1,
                "ORT_QMOE_SHARED_ASYNC=1 requires ORT_QMOE_SHARED_PINNED_REUSE=1.");
    cpu_threads_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_THREADS", 40), 1, 256);
    async_aux_ = resident_slots_ > 0 && ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_AUX_STREAM", 0) == 1;
    async_work_ = std::make_unique<CpuWork>(group_calls_, num_experts_, hidden_size_, inter_size_);
  }
  callback_timing_ = qmoe::CallbackTiming::FromEnvironment(layer_index_);
  ORT_ENFORCE(!callback_timing_ || (async_ && async_aux_),
              "QMoE callback trace requires shared async CPU + resident auxiliary stream.");
  if (resident_slots_ == 0) {
    if (ssd_cache_slots_ > 0) InitializeSsdStore();
    return;
  }
  resident_promotions_ = deterministic_replay_ ? 0 : std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_PROMOTIONS", 2), 1, 64);
  resident_decay_routes_ = std::max(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_DECAY_ROUTES", 4096), 1);
  resident_phase_scores_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_PHASE_SCORES", 0) == 1;
  resident_margin_percent_ = std::clamp(
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_MARGIN_PERCENT", 100), 100, 10000);
  resident_log_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_LOG", 1) == 1;
  cpu_timing_ = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_CPU_TIMING", 0) == 1;
  fc1_cols_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_FC1_COLS", 64), 32, 1024) / 32 * 32;
  fc2_cols_ = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_FC2_COLS", 128), 32, 1024) / 32 * 32;
  resident_bank_bytes_ = {static_cast<size_t>(SafeInt<size_t>(hidden_size_) * inter_size_),
                          static_cast<size_t>(SafeInt<size_t>(inter_size_) * hidden_size_ / 2),
                          static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * (hidden_size_ / 32) * sizeof(MLFloat16)),
                          static_cast<size_t>(SafeInt<size_t>(hidden_size_) * (inter_size_ / 32) * sizeof(MLFloat16)),
                          static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(MLFloat16)),
                          0};
  ORT_ENFORCE(resident_bank_bytes_[0] <= shared_layout_.fc1_scales - shared_layout_.fc1_weights &&
                  resident_bank_bytes_[2] <= shared_layout_.fc1_bias - shared_layout_.fc1_scales &&
                  resident_bank_bytes_[1] <= shared_layout_.fc2_scales - shared_layout_.fc2_weights &&
                  resident_bank_bytes_[3] <= shared_layout_.fc2_bias - shared_layout_.fc2_scales &&
                  resident_bank_bytes_[4] <= shared_layout_.fc2_weights - shared_layout_.fc1_bias,
              "QMoEOffload shared block banks are smaller than the resident runner layout.");
  size_t slab_bytes = 0;
  for (size_t bank = 0; bank < 5; ++bank) {
    resident_bank_offsets_[bank] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * physical_slots_, slab_bytes);
  }
  runner_ = std::make_unique<ck::CutlassMoeFCRunner<half, cutlass::uint4b_t>>(sm_, activation_type_, false, false);
  ORT_ENFORCE(!runner_->getTactics().empty(), "QMoEOffload has no compatible SM80 INT4 GEMM tactic.");
  const ck::MOEParallelismConfig parallelism;
  const int route_bound = std::max(kGroupedMoeMinRows, max_routes_);
  for (int route_rows = kGroupedMoeMinRows; route_rows <= route_bound; ++route_rows) {
    resident_workspace_bytes_ = std::max(
        resident_workspace_bytes_,
        runner_->getWorkspaceSize(route_rows, hidden_size_, inter_size_, physical_slots_, 1, activation_type_,
                                  parallelism, true, swiglu_fusion_));
  }
  if (stream_rows_ > 0) {
    const int stream_route_bound = SafeInt<int>(stream_rows_) * static_cast<int>(k_);
    const int workspace_experts = std::max(physical_slots_, stream_wave_);
    stream_workspace_bytes_ = resident_workspace_bytes_;
    for (int route_rows = kGroupedMoeMinRows; route_rows <= stream_route_bound; route_rows += route_rows < 1024 ? 1 : 16) {
      stream_workspace_bytes_ = std::max(
          stream_workspace_bytes_,
          runner_->getWorkspaceSize(route_rows, hidden_size_, inter_size_, workspace_experts, 1, activation_type_,
                                    parallelism, true, swiglu_fusion_));
    }
    stream_workspace_bytes_ = std::max(
        stream_workspace_bytes_,
        runner_->getWorkspaceSize(stream_route_bound, hidden_size_, inter_size_, workspace_experts, 1, activation_type_,
                                  parallelism, true, swiglu_fusion_));
  }
  resident_slab_ = GetTransientScratchBuffer<uint8_t>(slab_bytes);
  if (dummy_slots_ > 0 && resident_slab_) {
    // Initialize the dedicated immutable dummy slot (C + S) to zero once so padding/miss reads never read uninitialized memory (F3).
    uint8_t* slab = resident_slab_.get();
    for (size_t bank = 0; bank < 5; ++bank) {
      const size_t off = resident_bank_offsets_[bank] + SafeInt<size_t>(dummy_slot_index_) * resident_bank_bytes_[bank];
      CUDA_CALL_THROW(cudaMemset(slab + off, 0, resident_bank_bytes_[bank]));
    }
  }
  if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_PIN_EXPERTS", 0) == 1) {
    auto pinned_budget = GetCudaHostPinnedMemoryBudget();
    const bool first_owner =
        !pinned_budget || pinned_budget->RegisterHostRange(expert_blocks_->DataRaw(), expert_blocks_->SizeInBytes());
    if (first_owner) {
      const auto registered = cudaHostRegister(const_cast<void*>(expert_blocks_->DataRaw()), expert_blocks_->SizeInBytes(),
                                               cudaHostRegisterPortable | cudaHostRegisterReadOnly);
      if (registered != cudaSuccess) {
        if (pinned_budget) static_cast<void>(pinned_budget->UnregisterHostRange(expert_blocks_->DataRaw(), true));
        ORT_THROW("QMoEOffload cannot pin its CPU expert blocks: ", cudaGetErrorString(registered));
      }
    }
    registered_host_ptrs_.push_back(expert_blocks_->DataRaw());
    experts_registered_ = true;
    all_expert_banks_registered_ = true;
  }
  // Double-buffered device slot table: 2 epochs * num_experts_ (v3 Section 7.5 / F3).
  slot_table_dev_ = GetTransientScratchBuffer<uint8_t>(SafeInt<size_t>(2) * num_experts_ * sizeof(int));
  ORT_ENFORCE(slot_table_dev_ != nullptr, "QMoEOffload cannot allocate its device slot table.");
  ORT_ENFORCE(resident_slab_ != nullptr, "QMoEOffload cannot allocate its resident expert slab of ", slab_bytes, " bytes.");
  slot_expert_.assign(physical_slots_, -1);
  expert_slot_.assign(num_experts_, -1);
  expert_score_.assign(num_experts_, 0.0f);
  if (resident_phase_scores_) decode_score_.assign(num_experts_, 0.0f);

  std::vector<int64_t> initial_experts = info.GetAttrsOrDefault<int64_t>("initial_experts");
  if (!initial_experts.empty()) {
    const int populate_count = std::min(resident_slots_, static_cast<int>(initial_experts.size()));
    for (int slot = 0; slot < populate_count; ++slot) {
      const int expert = static_cast<int>(initial_experts[slot]);
      ORT_ENFORCE(expert >= 0 && expert < num_experts_ && expert_slot_[expert] < 0,
                  "QMoEOffload invalid or duplicate initial_experts entry ", expert, " at slot ", slot, ".");
      const size_t block_offset = SafeInt<size_t>(expert) * shared_layout_.stride;
      const uint8_t* block = expert_blocks_->Data<uint8_t>() + block_offset;
      const std::array<size_t, 5> sources{shared_layout_.fc1_weights, shared_layout_.fc2_weights,
                                          shared_layout_.fc1_scales, shared_layout_.fc2_scales, shared_layout_.fc1_bias};
      for (size_t bank = 0; bank < sources.size(); ++bank) {
        const size_t slot_offset = resident_bank_offsets_[bank] + SafeInt<size_t>(slot) * resident_bank_bytes_[bank];
        CUDA_CALL_THROW(cudaMemcpy(resident_slab_.get() + slot_offset, block + sources[bank],
                                   resident_bank_bytes_[bank], cudaMemcpyHostToDevice));
      }
      slot_expert_[slot] = expert;
      expert_slot_[expert] = slot;
      const float prior = 4.0f + static_cast<float>(resident_slots_ - slot) * 0.25f;
      expert_score_[expert] = prior;
      if (resident_phase_scores_) decode_score_[expert] = prior;
    }
    CUDA_CALL_THROW(cudaMemcpy(CurrentSlotTableDev(), expert_slot_.data(),
                               SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice));
    slot_table_dirty_ = false;
  }
  if (stream_rows_ > 0) {
    for (auto& offsets : stream_bank_offsets_) {
      for (size_t bank = 0; bank < 5; ++bank) {
        offsets[bank] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * stream_wave_, stream_landing_bytes_);
      }
    }
    stream_shared_ = session_controller_ ? session_controller_->LandingRing()
                                         : std::make_shared<onnxruntime::cuda::QMoESessionLandingRing>();
  }
  if (host_complement_mode_ && resident_slots_ > 0 && resident_slots_ < num_experts_) {
    InitializeComplementMode();
  }
  if (ssd_cache_slots_ > 0) {
    InitializeSsdStore();
  }
}

void QMoEOffload::InitializeComplementMode() {
  complement_stride_ = nvfp4_mode_ ? nvfp4_layout_.stride : shared_layout_.stride;
  ORT_ENFORCE(complement_stride_ > 0, "QMoEOffload complement mode requires valid expert block stride.");
  complement_slots_ = (num_experts_ - resident_slots_) + spare_slots_ + 2;
  const size_t total_comp_bytes = SafeInt<size_t>(complement_slots_) * complement_stride_;
  complement_host_slab_ = AllocateBufferOnCPUPinned<uint8_t>(total_comp_bytes);
  ORT_ENFORCE(complement_host_slab_ != nullptr,
              "QMoEOffload failed to allocate complement host slab of ", total_comp_bytes, " bytes.");
  expert_host_slot_.assign(num_experts_, -1);
  host_slot_expert_.assign(complement_slots_, -1);
  int next_host_slot = 0;
  for (int e = 0; e < num_experts_; ++e) {
    if (expert_slot_[e] >= 0) continue;
    ORT_ENFORCE(next_host_slot < complement_slots_, "QMoEOffload complement host slots exhausted during init.");
    uint8_t* dst = complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(next_host_slot) * complement_stride_);
    if (expert_blocks_) {
      const uint8_t* src = expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(e) * complement_stride_);
      std::memcpy(dst, src, complement_stride_);
    } else if (nvfp4_mode_) {
      std::memset(dst, 0, complement_stride_);
      const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
      const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
      std::memcpy(dst + nvfp4_layout_.fc1_weights,
                  static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[0]),
                  resident_bank_bytes_[0]);
      std::memcpy(dst + nvfp4_layout_.fc2_weights,
                  static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[1]),
                  resident_bank_bytes_[1]);
      std::memcpy(dst + nvfp4_layout_.fc1_scales,
                  static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[2]),
                  resident_bank_bytes_[2]);
      std::memcpy(dst + nvfp4_layout_.fc2_scales,
                  static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[3]),
                  resident_bank_bytes_[3]);
      std::memcpy(dst + nvfp4_layout_.fc1_global_scale, fc1_g_base + e, sizeof(float));
      std::memcpy(dst + nvfp4_layout_.fc2_global_scale, fc2_g_base + e, sizeof(float));
    }
    expert_host_slot_[e] = next_host_slot;
    host_slot_expert_[next_host_slot] = e;
    ++next_host_slot;
  }
}

void QMoEOffload::CopyOrTransposeScaleBankToHost(size_t bank, const uint8_t* src, uint8_t* dst) const noexcept {
  if ((int4_bank_mode_ || int2_bank_mode_) && (bank == 2 || bank == 3)) {
    const int64_t scale_blk = int2_bank_mode_ ? int64_t{int2_block_size_} : int64_t{32};
    const int64_t rows = (bank == 2) ? (int64_t{2} * inter_size_) : int64_t{hidden_size_};
    const int64_t cols = (bank == 2) ? (int64_t{hidden_size_} / scale_blk) : (int64_t{inter_size_} / scale_blk);
    qmoe_shared::TransposeInt4Scales(reinterpret_cast<const uint16_t*>(src),
                                     reinterpret_cast<uint16_t*>(dst), rows, cols);
  } else {
    std::memcpy(dst, src, resident_bank_bytes_[bank]);
  }
}

uint8_t* QMoEOffload::AcquireStagedScaleBuffer(size_t bytes) const {
  constexpr size_t kMaxStagedScaleBuffers = 8;
  std::lock_guard<std::mutex> lock(staged_scales_mutex_);
  for (auto& buf : staged_scale_buffers_) {
    if (!buf || buf->pending_event) continue;
    if (buf->in_flight) {
      if (buf->done_event != nullptr && cudaEventQuery(buf->done_event) == cudaSuccess) {
        buf->in_flight = false;
      } else {
        static_cast<void>(cudaGetLastError());
        continue;
      }
    }
    if (buf->data.size() < bytes) {
      buf->data.resize(bytes);
    }
    buf->pending_event = true;
    buf->use_seq = ++staged_scales_seq_;
    return buf->data.data();
  }
  if (staged_scale_buffers_.size() >= kMaxStagedScaleBuffers) {
    StagedScaleBuffer* oldest = nullptr;
    for (auto& buf : staged_scale_buffers_) {
      if (buf && !buf->pending_event && buf->in_flight && buf->done_event != nullptr) {
        if (oldest == nullptr || buf->use_seq < oldest->use_seq) {
          oldest = buf.get();
        }
      }
    }
    if (oldest != nullptr) {
      CUDA_CALL_THROW(cudaEventSynchronize(oldest->done_event));
      oldest->in_flight = false;
      if (oldest->data.size() < bytes) {
        oldest->data.resize(bytes);
      }
      oldest->pending_event = true;
      oldest->use_seq = ++staged_scales_seq_;
      return oldest->data.data();
    }
  }
  auto buf = std::make_unique<StagedScaleBuffer>();
  buf->data.resize(bytes);
  buf->pending_event = true;
  buf->use_seq = ++staged_scales_seq_;
  uint8_t* ptr = buf->data.data();
  staged_scale_buffers_.push_back(std::move(buf));
  return ptr;
}

void QMoEOffload::RecordStagedScaleCompletion(cudaStream_t stream) const noexcept {
  std::lock_guard<std::mutex> lock(staged_scales_mutex_);
  for (auto& buf : staged_scale_buffers_) {
    if (!buf || !buf->pending_event) continue;
    buf->pending_event = false;
    if (stream == nullptr) {
      buf->in_flight = false;
      continue;
    }
    if (buf->done_event == nullptr &&
        cudaEventCreateWithFlags(&buf->done_event, cudaEventDisableTiming) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      buf->done_event = nullptr;
    }
    if (buf->done_event != nullptr && cudaEventRecord(buf->done_event, stream) == cudaSuccess) {
      buf->in_flight = true;
    } else {
      static_cast<void>(cudaGetLastError());
      if (cudaStreamSynchronize(stream) == cudaSuccess) {
        buf->in_flight = false;
      } else {
        static_cast<void>(cudaGetLastError());
        buf->in_flight = true;
      }
    }
  }
}

void QMoEOffload::TrimStagedScaleBuffers(size_t max_retained) const noexcept {
  std::lock_guard<std::mutex> lock(staged_scales_mutex_);
  for (auto it = staged_scale_buffers_.begin();
       it != staged_scale_buffers_.end() && staged_scale_buffers_.size() > max_retained;) {
    auto& buf = *it;
    if (!buf) {
      it = staged_scale_buffers_.erase(it);
      continue;
    }
    if (buf->pending_event) {
      ++it;
      continue;
    }
    if (buf->in_flight) {
      if (buf->done_event != nullptr && cudaEventQuery(buf->done_event) == cudaSuccess) {
        buf->in_flight = false;
      } else {
        static_cast<void>(cudaGetLastError());
        ++it;
        continue;
      }
    }
    if (buf->done_event != nullptr) {
      static_cast<void>(cudaEventDestroy(buf->done_event));
      buf->done_event = nullptr;
    }
    it = staged_scale_buffers_.erase(it);
  }
}

void QMoEOffload::InitializeBoundedHostCache() {
  ORT_ENFORCE(nvfp4_mode_ && !expert_blocks_ && (mxfp4_mode_ || int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_ || (nvfp4_fc1_g_ && nvfp4_fc2_g_)) &&
                  (stream_rows_ == 0 || v4_planned_mode_),
              "Bounded host cache requires file-backed banks, valid global scales, and no legacy shared streaming.");
  // A deterministic per-layer share is independent of construction order and other sessions.
  // Unused shares require a session-owned planner before they can safely be redistributed.
  const size_t max_cold_slots = static_cast<size_t>(std::max(1, num_experts_ - base_resident_slots_));
  const size_t slots = std::min(max_cold_slots, host_cache_bytes_ / nvfp4_layout_.stride);
  ORT_ENFORCE(slots >= 1, "Host cache budget is too small for one expert per layer (", nvfp4_layout_.stride, " bytes).");
  const void* fc1_g_ptr = nvfp4_fc1_g_ ? nvfp4_fc1_g_->DataRaw() : default_global_scales_.data();
  const void* fc2_g_ptr = nvfp4_fc2_g_ ? nvfp4_fc2_g_->DataRaw() : default_global_scales_.data();
  auto bank_path = [this](size_t b) -> const char* {
    return v4_bank_paths_[b].empty() ? nullptr : v4_bank_paths_[b].c_str();
  };
  const qmoe_shared::FileExpertStore::MappedBank banks[]{
      {nvfp4_fc1_w_->DataRaw(), resident_bank_bytes_[0], nvfp4_layout_.fc1_weights, bank_path(0), v4_bank_offsets_[0]},
      {nvfp4_fc2_w_->DataRaw(), resident_bank_bytes_[1], nvfp4_layout_.fc2_weights, bank_path(1), v4_bank_offsets_[1]},
      {nvfp4_fc1_s_->DataRaw(), resident_bank_bytes_[2], nvfp4_layout_.fc1_scales, bank_path(2), v4_bank_offsets_[2]},
      {nvfp4_fc2_s_->DataRaw(), resident_bank_bytes_[3], nvfp4_layout_.fc2_scales, bank_path(3), v4_bank_offsets_[3]},
      {fc1_g_ptr, sizeof(float), nvfp4_layout_.fc1_global_scale, bank_path(4), v4_bank_offsets_[4]},
      {fc2_g_ptr, sizeof(float), nvfp4_layout_.fc2_global_scale, bank_path(5), v4_bank_offsets_[5]}};
  ORT_ENFORCE(file_expert_store_.InitializeMapped(banks, std::size(banks), num_experts_, nvfp4_layout_.stride, slots),
              "Bounded host cache requires immutable regular-file-backed initializers; cannot resolve source banks.");
  if (uint8_t* cache_base = file_expert_store_.CacheBase()) {
    const size_t cache_bytes = file_expert_store_.CacheBytes();
    const size_t reg_bytes = (cache_bytes + size_t{4095}) & ~size_t{4095};
    const bool allow_pin_by_budget =
        !(v4_planned_mode_ && v4_policy_.pinned_bytes_explicit);
    if (allow_pin_by_budget && ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PIN_HOST_CACHE", 1) == 1) {
      auto pinned_budget = GetCudaHostPinnedMemoryBudget();
      bool registered_in_ledger = false;
      try {
        registered_in_ledger = !pinned_budget || pinned_budget->RegisterHostRange(cache_base, reg_bytes);
      } catch (...) {
        // The pinned-memory budget rejected the reservation. Leave the cache pageable instead of pinning it
        // outside the ledger, where teardown would have no ownership record to release.
        return;
      }
      if (cudaHostRegister(cache_base, reg_bytes,
                           cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
        registered_host_ptrs_.push_back(cache_base);
        experts_registered_ = true;
        host_cache_mapped_ = true;
      } else {
        if (pinned_budget && registered_in_ledger) {
          static_cast<void>(pinned_budget->UnregisterHostRange(cache_base, true));
        }
        static_cast<void>(cudaGetLastError());
      }
    }
  }
}

bool QMoEOffload::SwapHostCandidateForVictim(int candidate, int evicted, int victim_slab_slot,
                                             cudaStream_t stream) const {
  if (!nvfp4_mode_ || int3_bank_mode_ || int4_bank_mode_ || int2_bank_mode_ || host_cache_bytes_ == 0 || !resident_slab_ || evicted < 0 ||
      victim_slab_slot < 0 || !swap_victim_to_host_cache_) {
    return false;
  }
  uint8_t* dst = file_expert_store_.BeginReplace(candidate, evicted);
  if (dst == nullptr) {
    ++victim_swap_fallbacks_;
    return false;
  }
  const std::array<size_t, 6> dst_offs{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                       nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales,
                                       nvfp4_layout_.fc1_global_scale, nvfp4_layout_.fc2_global_scale};
  const uint8_t* slab = resident_slab_.get();
  bool ok = true;
  for (size_t bank = 0; bank < dst_offs.size() && ok; ++bank) {
    const size_t src_off = resident_bank_offsets_[bank] +
                           static_cast<size_t>(SafeInt<size_t>(victim_slab_slot) * resident_bank_bytes_[bank]);
    ok = cudaMemcpyAsync(dst + dst_offs[bank], slab + src_off, resident_bank_bytes_[bank],
                         cudaMemcpyDeviceToHost, stream) == cudaSuccess;
  }
  ok = (cudaStreamSynchronize(stream) == cudaSuccess) && ok;
  file_expert_store_.FinishReplace(evicted, ok);
  host_slot_table_dirty_ = true;
  ++(ok ? victim_swaps_ : victim_swap_fallbacks_);
  return ok;
}

void QMoEOffload::InitializeSsdStore() {
  const size_t stride = nvfp4_mode_ ? nvfp4_layout_.stride : shared_layout_.stride;
  ORT_ENFORCE(stride > 0 && ssd_cache_slots_ > 0, "QMoEOffload SSD store requires positive stride and cache slots.");
  std::string path = ssd_store_path_;
  if ((path.empty() || path == "auto") && v4_planned_mode_ && !v4_policy_.derived_cache_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(v4_policy_.derived_cache_dir, ec);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "ort_qmoe_ssd_%lld_%p.bin",
                  static_cast<long long>(layer_index_), static_cast<const void*>(this));
    path = (v4_policy_.derived_cache_dir / fname).string();
    ssd_temp_file_ = path;
  } else if (path.empty() || path == "auto") {
    char buf[256];
#if defined(_WIN32)
    const char* tmp_dir = std::getenv("TEMP");
    if (!tmp_dir || !*tmp_dir) tmp_dir = std::getenv("TMP");
    if (!tmp_dir || !*tmp_dir) tmp_dir = ".";
    std::snprintf(buf, sizeof(buf), "%s\\ort_qmoe_ssd_%lld_%p.bin",
                  tmp_dir, static_cast<long long>(layer_index_), static_cast<const void*>(this));
#else
    std::snprintf(buf, sizeof(buf), "/tmp/ort_qmoe_ssd_%lld_%p.bin",
                  static_cast<long long>(layer_index_), static_cast<const void*>(this));
#endif
    path = buf;
    ssd_temp_file_ = path;
  }
  bool need_write = false;
  {
    std::ifstream check_in(path, std::ios::binary | std::ios::ate);
    const size_t expected_bytes = SafeInt<size_t>(num_experts_) * stride;
    if (!check_in || static_cast<size_t>(check_in.tellg()) < expected_bytes) {
      need_write = true;
    }
  }
  if (need_write) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ORT_ENFORCE(static_cast<bool>(out), "QMoEOffload failed to create SSD backing file: ", path);
    if (expert_blocks_) {
      out.write(reinterpret_cast<const char*>(expert_blocks_->DataRaw()),
                static_cast<std::streamsize>(SafeInt<size_t>(num_experts_) * stride));
    } else if (nvfp4_mode_) {
      std::vector<uint8_t> blk(stride, 0);
      const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
      const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
      for (int e = 0; e < num_experts_; ++e) {
        std::memcpy(blk.data() + nvfp4_layout_.fc1_weights,
                    static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[0]),
                    resident_bank_bytes_[0]);
        std::memcpy(blk.data() + nvfp4_layout_.fc2_weights,
                    static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[1]),
                    resident_bank_bytes_[1]);
        std::memcpy(blk.data() + nvfp4_layout_.fc1_scales,
                    static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[2]),
                    resident_bank_bytes_[2]);
        std::memcpy(blk.data() + nvfp4_layout_.fc2_scales,
                    static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(e) * resident_bank_bytes_[3]),
                    resident_bank_bytes_[3]);
        std::memcpy(blk.data() + nvfp4_layout_.fc1_global_scale, fc1_g_base + e, sizeof(float));
        std::memcpy(blk.data() + nvfp4_layout_.fc2_global_scale, fc2_g_base + e, sizeof(float));
        out.write(reinterpret_cast<const char*>(blk.data()), static_cast<std::streamsize>(stride));
      }
    }
    out.flush();
    ORT_ENFORCE(static_cast<bool>(out), "QMoEOffload failed to write SSD backing file: ", path);
  }
  ORT_ENFORCE(file_expert_store_.Initialize(path.c_str(), 0, num_experts_, stride,
                                            static_cast<size_t>(ssd_cache_slots_), alignof(uint16_t)),
              "QMoEOffload failed to initialize FileExpertStore from ", path);
}

Status QMoEOffload::EnsurePersistentDecodeState(OpKernelContext* context, size_t min_gpu_bytes,
                                                size_t min_host_bytes, cudaStream_t stream) const {
  const size_t telemetry_bytes = offload_telemetry_ ? ((sizeof(QMoEOffloadTelemetry) + 255) & ~size_t{255}) : 0;
  const size_t want_gpu = std::max(min_gpu_bytes, size_t{256} << 10) + 512 + telemetry_bytes;
  const size_t raw_slot_bytes = static_cast<size_t>(SafeInt<size_t>(num_experts_) * sizeof(int));
  const size_t slot_table_bytes = (raw_slot_bytes + 255) & ~size_t{255};
  const size_t want_host = std::max(min_host_bytes, size_t{256} << 10) + 512 + slot_table_bytes;
  if (!decode_state_) {
    decode_state_ = std::make_unique<PersistentDecodeState>();
  }
  if (!decode_state_->scratch || decode_state_->scratch_bytes < want_gpu) {
    decode_state_->scratch = GetScratchBuffer<uint8_t>(want_gpu, GetComputeStream(context));
    ORT_RETURN_IF_NOT(decode_state_->scratch != nullptr, "QMoEOffload failed to allocate persistent decode GPU scratch.");
    decode_state_->scratch_bytes = want_gpu;
    const size_t seq_off = ((want_gpu - 256 - telemetry_bytes) + 255) & ~size_t{255};
    decode_state_->doorbell_seq_dev = reinterpret_cast<uint64_t*>(decode_state_->scratch.get() + seq_off);
    decode_state_->telemetry =
        offload_telemetry_ ? reinterpret_cast<QMoEOffloadTelemetry*>(decode_state_->scratch.get() + seq_off + 256)
                           : nullptr;
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(decode_state_->doorbell_seq_dev, 0, sizeof(uint64_t), stream));
    if (decode_state_->telemetry) {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(decode_state_->telemetry, 0, sizeof(QMoEOffloadTelemetry), stream));
    }
  }
  if (!decode_state_->pinned || decode_state_->pinned_bytes < want_host) {
    ORT_RETURN_IF(want_host > shared_pinned_limit_,
                  "QMoEOffload persistent decode pinned buffer (", want_host,
                  " bytes) exceeds configured pinned_bytes limit (", shared_pinned_limit_, " bytes).");
    if (decode_state_->pinned && session_controller_) {
      session_controller_->BumpGraphGeneration();
    }
    if (decode_state_->pinned) {
      DoorbellService::Instance().DetachNode(this);
    }
    decode_state_->ReleasePinned(true);
    auto sess_pinned = session_controller_ ? session_controller_->PinnedBudget() : nullptr;
    auto host_ledger = GetCudaHostPinnedMemoryBudget();
    CudaDeviceMemoryBudget::Reservation sess_res;
    CudaDeviceMemoryBudget::Reservation host_res;
    auto try_reserve_decode_pinned = [&]() -> bool {
      try {
        if (sess_pinned) sess_res = sess_pinned->Reserve(want_host);
        if (host_ledger) host_res = host_ledger->ReserveAllocated(want_host);
        return true;
      } catch (...) {
        sess_res = CudaDeviceMemoryBudget::Reservation{};
        host_res = CudaDeviceMemoryBudget::Reservation{};
        return false;
      }
    };
    if (!try_reserve_decode_pinned()) {
      {
        auto& dma_state = DevicePrefillDmaState::ForDevice(device_id_);
        std::lock_guard<std::mutex> dma_lock(dma_state.mutex);
        if (dma_state.host_staging[0] != nullptr || dma_state.host_staging[1] != nullptr) {
          if (dma_state.dma_stream) {
            static_cast<void>(cudaStreamSynchronize(dma_state.dma_stream));
          }
          dma_state.FreeHostStagingLocked();
          dma_state.FreeHostActiveMaskLocked();
        }
      }
      if (session_controller_) {
        SessionPromotionBudget::Instance().ReleaseIdleBounce(session_controller_.get());
      }
      bool reserved = try_reserve_decode_pinned();
      if (!reserved && stream_shared_ && stream_shared_->pinned) {
        std::lock_guard<std::mutex> ring_lock(stream_shared_->mutex);
        if (stream_shared_->pinned && stream_shared_->pinned_bytes > 0) {
          if (stream_shared_->copy_stream) {
            static_cast<void>(cudaStreamSynchronize(stream_shared_->copy_stream));
          }
          auto host_ledger_free = GetCudaHostPinnedMemoryBudget();
          const size_t free_bytes = stream_shared_->pinned_bytes;
          if (sess_pinned) sess_pinned->BeginFree(free_bytes);
          if (host_ledger_free) host_ledger_free->BeginFreeAllocated(free_bytes);
          const bool ok = (cudaFreeHost(stream_shared_->pinned) == cudaSuccess);
          stream_shared_->pinned = nullptr;
          stream_shared_->pinned_bytes = 0;
          if (sess_pinned) sess_pinned->FinishFree(free_bytes, ok);
          if (host_ledger_free) host_ledger_free->FinishFreeAllocated(free_bytes, ok);
        }
        reserved = try_reserve_decode_pinned();
      }
      if (!reserved) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                               "QMoEOffload persistent decode pinned budget exhausted (requested ", want_host,
                               " bytes).");
      }
    }
    if (!peer_devices_.empty() && peer_resident_slots_ > 0) {
      uint8_t* raw_portable = nullptr;
      CUDA_RETURN_IF_ERROR(
          cudaHostAlloc(reinterpret_cast<void**>(&raw_portable), want_host,
                        cudaHostAllocMapped | cudaHostAllocPortable));
      decode_state_->pinned = PinnedBuffer(raw_portable, [](uint8_t* p) {
        if (p) static_cast<void>(cudaFreeHost(p));
      });
    } else {
      decode_state_->pinned = AllocateBufferOnCPUPinned<uint8_t>(want_host);
    }
    ORT_RETURN_IF_NOT(decode_state_->pinned != nullptr, "QMoEOffload failed to allocate persistent decode pinned buffer.");
    if (sess_res.Active()) sess_res.Commit();
    if (host_res.Active()) host_res.Commit();
    decode_state_->pinned_bytes = want_host;
    decode_state_->pinned_accounted_bytes = want_host;
    decode_state_->session_pinned_budget = std::move(sess_pinned);
    std::memset(decode_state_->pinned.get(), 0, want_host);
    const size_t meta_off = ((want_host - 256 - slot_table_bytes) + 255) & ~size_t{255};
    uint8_t* meta_ptr = decode_state_->pinned.get() + meta_off;
    decode_state_->doorbell_req_host = reinterpret_cast<volatile uint64_t*>(meta_ptr + 0);
    decode_state_->doorbell_done_host = reinterpret_cast<volatile uint64_t*>(meta_ptr + 8);
    decode_state_->doorbell_tile_rows_host = reinterpret_cast<volatile int32_t*>(meta_ptr + 16);
    decode_state_->peer_doorbell_req_host = reinterpret_cast<volatile uint64_t*>(meta_ptr + 24);
    decode_state_->peer_doorbell_done_host = reinterpret_cast<volatile uint64_t*>(meta_ptr + 80);
    decode_state_->pinned_slot_table = reinterpret_cast<int32_t*>(meta_ptr + 256);
    decode_state_->d_pinned_on_peer.fill(nullptr);
    decode_state_->d_peer_req_on_peer.fill(nullptr);
    decode_state_->d_peer_done_on_peer.fill(nullptr);
    if (!peer_devices_.empty() && peer_resident_slots_ > 0) {
      int prev_dev = -1;
      const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      for (size_t p = 0; p < peer_devices_.size(); ++p) {
        CUDA_RETURN_IF_ERROR(cudaSetDevice(peer_devices_[p].device_id));
        uint8_t* mapped_peer = nullptr;
        cudaError_t map_err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_peer),
                                                       decode_state_->pinned.get(), 0);
        if (map_err != cudaSuccess) {
          if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
          CUDA_RETURN_IF_ERROR(map_err);
        }
        decode_state_->d_pinned_on_peer[p] = mapped_peer;
        decode_state_->d_peer_req_on_peer[p] = reinterpret_cast<volatile uint64_t*>(mapped_peer + meta_off + 24) + p;
        decode_state_->d_peer_done_on_peer[p] = reinterpret_cast<volatile uint64_t*>(mapped_peer + meta_off + 80) + p;
      }
      if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
    }
    decode_state_->last_serviced_seq = 0;
    decode_state_->launched_seq = 0;
    decode_state_->last_promoted_seq = 0;
    if (decode_state_->doorbell_seq_dev) {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(decode_state_->doorbell_seq_dev, 0, sizeof(uint64_t), stream));
    }
    const auto& eff_exp_slot = EffectiveExpertSlot();
    if (!eff_exp_slot.empty()) {
      std::memcpy(decode_state_->pinned_slot_table, eff_exp_slot.data(),
                  SafeInt<size_t>(num_experts_) * sizeof(int));
    }
  }
  if (!decode_state_->completed) {
    decode_state_->completed = std::make_shared<bool>(true);
  }
  if (!decode_state_->invocation_rec) {
    decode_state_->invocation_rec = std::make_shared<onnxruntime::cuda::QMoEInvocationRecord>();
    decode_state_->invocation_rec->layer_index = layer_index_;
    decode_state_->invocation_rec->node_name = Info().node().Name();
  }
  if (!decode_state_->tile) {
    decode_state_->tile = std::make_unique<AsyncTile>();
    decode_state_->tile->node = this;
    decode_state_->tile->completed = decode_state_->completed;
    decode_state_->tile->invocation = decode_state_->invocation_rec;
    decode_state_->tile->persistent = true;
  }
  if (doorbell_enabled_ && !decode_state_->registered_with_doorbell) {
    if (resident_promotions_ > 0 && spare_slots_ > 0) {
      if (!promo_stream_) {
        int least_prio = 0, greatest_prio = 0;
        if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
          CUDA_RETURN_IF_ERROR(cudaStreamCreateWithPriority(&promo_stream_, cudaStreamNonBlocking, least_prio));
        } else {
          CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&promo_stream_, cudaStreamNonBlocking));
        }
      }
      if (!promo_ready_) {
        CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&promo_ready_, cudaEventDisableTiming));
      }
    }
    decode_state_->registered_with_doorbell = true;
    DoorbellService::Instance().RegisterNode(this);
  }
  return Status::OK();
}

void QMoEOffload::ServiceDoorbell() const {
  if (!decode_state_ || !decode_state_->tile) return;
  if (decode_state_->doorbell_done_host &&
      *decode_state_->doorbell_done_host >= decode_state_->last_serviced_seq) {
    if (decode_state_->invocation_rec) decode_state_->invocation_rec->MarkCpuDone();
    return;
  }
  ++decode_state_->cpu_doorbell_wakeups;
  const int t_rows = std::max(1, static_cast<int>(*decode_state_->doorbell_tile_rows_host));
  decode_state_->tile->tile_rows = t_rows;
  try {
    RunAsyncCpu(*decode_state_->tile);
  } catch (const std::exception& ex) {
    async_error_message_ = ex.what();
    async_failed_.store(true, std::memory_order_release);
    if (decode_state_->invocation_rec) decode_state_->invocation_rec->MarkFailed(ex.what());
  } catch (...) {
    async_error_message_ = "Unknown exception in QMoEOffload doorbell CPU worker";
    async_failed_.store(true, std::memory_order_release);
    if (decode_state_->invocation_rec) decode_state_->invocation_rec->MarkFailed(async_error_message_);
  }
  // Commit any completed cross-layer async promotion for the NEXT layer (`nodes_[cursor_ % n]`)
  // BEFORE releasing `*doorbell_done_host` on the current layer, while the next layer is guaranteed
  // idle on both the GPU (`stream` is waiting inside current layer's MergeFinalizeCombineKernel) and CPU!
  DoorbellService::Instance().CheckAndCommitBeforeDoorbellRelease(this);
  std::atomic_thread_fence(std::memory_order_release);
  *decode_state_->doorbell_done_host = decode_state_->last_serviced_seq;
}

qmoe::CrossLayerSite QMoEOffload::DescribeCrossLayerSite() const noexcept {
  qmoe::CrossLayerSite site;
  site.session = session_controller_.get();
  site.layer_index = layer_index_;
  site.doorbell_pending = decode_state_ && decode_state_->doorbell_req_host &&
                          *decode_state_->doorbell_req_host > decode_state_->last_serviced_seq;
  return site;
}

bool QMoEOffload::TryPrepareCrossLayerPromotion(CrossLayerPromoRequest* out_req) const noexcept {
  if (!out_req || !nvfp4_mode_ || !resident_slab_ || !slot_table_dev_ || !decode_state_ ||
      !decode_state_->pinned_slot_table || !async_work_ || resident_slots_ <= 0 ||
      spare_slots_ <= 0 || resident_promotions_ <= 0 || !pending_promotions_.empty() ||
      IsInQMoEWarmup(session_controller_.get())) {
    return false;
  }
  constexpr float kMinScore = 1.5f;
  constexpr float kMargin = 0.75f;
  const auto& scores = resident_phase_scores_ && resident_decode_active_ ? decode_score_ : expert_score_;
  auto effective_score = [&](int e) noexcept -> float {
    float s = scores[e];
    if (static_cast<size_t>(e) < expert_presence_ema_.size()) {
      s += presence_ema_weight_ * expert_presence_ema_[e];
    }
    return s;
  };

  const auto& cold_routes = sync_routes_pending_ ? last_cold_routes_ : async_work_->expert_routes;
  int candidate = -1;
  float best = kMinScore - 1.0f;
  for (int expert = 0; expert < num_experts_; ++expert) {
    if (cold_routes[expert].empty() || expert_slot_[expert] >= 0 ||
        (!peer_expert_slot_.empty() && peer_expert_slot_[expert] >= 0)) {
      continue;
    }
    const float cand_score = effective_score(expert);
    if (cand_score > best) {
      candidate = expert;
      best = cand_score;
    }
  }
  if (candidate < 0) return false;

  // Protect the top 75% of static initial experts when running without a separate host RAM cache.
  const int min_evict_slot = (host_cache_bytes_ == 0 && !host_complement_mode_)
                                 ? ((base_resident_slots_ * 3) / 4)
                                 : 0;
  int active_residents = 0;
  int target_slot = -1;
  for (int idx = 0; idx < resident_slots_ + spare_slots_; ++idx) {
    if (slot_expert_[idx] >= 0) {
      ++active_residents;
    } else if (target_slot < 0 && idx >= min_evict_slot) {
      target_slot = idx;
    }
  }
  if (target_slot < 0) return false;

  int victim_slot = -1;
  int evicted = -1;
  if (active_residents >= resident_slots_) {
    float lowest = std::numeric_limits<float>::infinity();
    for (int idx = min_evict_slot; idx < resident_slots_ + spare_slots_; ++idx) {
      if (slot_expert_[idx] >= 0) {
        const float res_score = effective_score(slot_expert_[idx]);
        if (res_score < lowest) {
          lowest = res_score;
          victim_slot = idx;
        }
      }
    }
    if (victim_slot < 0) return false;
    const float threshold = lowest * (static_cast<float>(resident_margin_percent_) / 100.0f) + kMargin;
    if (best < threshold) return false;
    evicted = slot_expert_[victim_slot];
  } else if (min_evict_slot > 0) {
    const float threshold = 4.0f * (static_cast<float>(resident_margin_percent_) / 100.0f) + kMargin;
    if (best < threshold) return false;
  }

  out_req->node = this;
  out_req->device_id = owned_layer_cache_ ? owned_layer_cache_->device_id : 0;
  out_req->candidate = candidate;
  out_req->target_slot = target_slot;
  out_req->victim_slot = victim_slot;
  out_req->evicted_expert = evicted;
  out_req->placement_epoch = placement_epoch_;
  return true;
}

bool QMoEOffload::ExecuteCrossLayerPromotionDma(const CrossLayerPromoRequest& req, uint8_t* pinned_bounce_buf,
                                                size_t bounce_cap) const noexcept {
  if (!pinned_bounce_buf || !nvfp4_mode_ || !resident_slab_ || req.candidate < 0 ||
      req.candidate >= num_experts_ || req.target_slot < 0 || req.target_slot >= physical_slots_) {
    return false;
  }
  size_t total_expert_bytes = 0;
  std::array<size_t, 6> bounce_offs{};
  for (size_t b = 0; b < 6; ++b) {
    bounce_offs[b] = total_expert_bytes;
    total_expert_bytes += (resident_bank_bytes_[b] + 255) & ~size_t{255};
  }
  if (total_expert_bytes > bounce_cap) return false;

  int cur_dev = -1;
  if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != req.device_id) {
    if (cudaSetDevice(req.device_id) != cudaSuccess) return false;
  }
  if (!promo_stream_) {
    int least_prio = 0, greatest_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
      if (cudaStreamCreateWithPriority(&promo_stream_, cudaStreamNonBlocking, least_prio) != cudaSuccess) return false;
    } else {
      if (cudaStreamCreateWithFlags(&promo_stream_, cudaStreamNonBlocking) != cudaSuccess) return false;
    }
  }
  if (!promo_ready_) {
    if (cudaEventCreateWithFlags(&promo_ready_, cudaEventDisableTiming) != cudaSuccess) return false;
  }

  // Pre-touch evicted victim's CPU weight pages on this background worker so if the victim is later
  // routed on the CPU, its pages are already resident in the OS working set.
  if (req.evicted_expert >= 0 && req.evicted_expert < num_experts_ && !expert_blocks_ &&
      nvfp4_fc1_w_ && nvfp4_fc2_w_) {
    volatile uint8_t sink = 0;
    const uint8_t* v_fc1 = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) +
                           static_cast<size_t>(req.evicted_expert) * resident_bank_bytes_[0];
    const uint8_t* v_fc2 = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) +
                           static_cast<size_t>(req.evicted_expert) * resident_bank_bytes_[1];
    for (size_t off = 0; off < resident_bank_bytes_[0]; off += 65536) sink ^= v_fc1[off];
    for (size_t off = 0; off < resident_bank_bytes_[1]; off += 65536) sink ^= v_fc2[off];
    (void)sink;
  }

  const uint8_t* host_sources[6]{};
  if (expert_blocks_) {
    const uint8_t* blk = expert_blocks_->Data<uint8_t>() +
                         static_cast<size_t>(req.candidate) * nvfp4_layout_.stride;
    host_sources[0] = blk + nvfp4_layout_.fc1_weights;
    host_sources[1] = blk + nvfp4_layout_.fc2_weights;
    host_sources[2] = blk + nvfp4_layout_.fc1_scales;
    host_sources[3] = blk + nvfp4_layout_.fc2_scales;
    host_sources[4] = blk + nvfp4_layout_.fc1_global_scale;
    host_sources[5] = blk + nvfp4_layout_.fc2_global_scale;
  } else if (nvfp4_fc1_w_ && nvfp4_fc2_w_ && nvfp4_fc1_s_ && nvfp4_fc2_s_) {
    const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
    const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
    host_sources[0] = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) +
                      static_cast<size_t>(req.candidate) * resident_bank_bytes_[0];
    host_sources[1] = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) +
                      static_cast<size_t>(req.candidate) * resident_bank_bytes_[1];
    host_sources[2] = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()) +
                      static_cast<size_t>(req.candidate) * resident_bank_bytes_[2];
    host_sources[3] = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()) +
                      static_cast<size_t>(req.candidate) * resident_bank_bytes_[3];
    host_sources[4] = reinterpret_cast<const uint8_t*>(fc1_g_base + req.candidate);
    host_sources[5] = reinterpret_cast<const uint8_t*>(fc2_g_base + req.candidate);
  } else {
    return false;
  }

  for (size_t bank = 0; bank < 6; ++bank) {
    CopyOrTransposeScaleBankToHost(bank, host_sources[bank], pinned_bounce_buf + bounce_offs[bank]);
  }
  uint8_t* slab = resident_slab_.get();
  for (size_t bank = 0; bank < 6; ++bank) {
    const size_t slot_offset =
        resident_bank_offsets_[bank] + static_cast<size_t>(req.target_slot) * resident_bank_bytes_[bank];
    if (cudaMemcpyAsync(slab + slot_offset, pinned_bounce_buf + bounce_offs[bank], resident_bank_bytes_[bank],
                        cudaMemcpyHostToDevice, promo_stream_) != cudaSuccess) {
      return false;
    }
  }
  if (nvfp4_fc1_b_ && resident_fc1_bias_slab_) {
    const size_t bias_row_bytes = static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(uint16_t));
    const uint8_t* src_b =
        static_cast<const uint8_t*>(nvfp4_fc1_b_->DataRaw()) +
        static_cast<size_t>(SafeInt<size_t>(req.candidate) * bias_row_bytes);
    uint8_t* dst_b =
        resident_fc1_bias_slab_.get() + static_cast<size_t>(SafeInt<size_t>(req.target_slot) * bias_row_bytes);
    if (cudaMemcpyAsync(dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice, promo_stream_) != cudaSuccess) {
      return false;
    }
  }
  if (cudaEventRecord(promo_ready_, promo_stream_) != cudaSuccess) return false;
  static_cast<void>(cudaStreamQuery(promo_stream_));
  return true;
}

bool QMoEOffload::TryCommitCrossLayerPromotion(const CrossLayerPromoRequest& req) const noexcept {
  if (req.node != this || !promo_ready_ || !promo_stream_ || !decode_state_ || !decode_state_->pinned_slot_table ||
      req.placement_epoch != placement_epoch_ ||
      req.target_slot < 0 || req.target_slot >= physical_slots_ ||
      req.candidate < 0 || req.candidate >= num_experts_) {
    return false;
  }
  int* dst_table = CurrentSlotTableDev();
  if (!dst_table) {
    return false;
  }
  if (cudaEventQuery(promo_ready_) != cudaSuccess) {
    return false;
  }

  std::memcpy(decode_state_->pinned_slot_table, expert_slot_.data(),
              static_cast<size_t>(num_experts_) * sizeof(int));
  if (req.evicted_expert >= 0 && req.evicted_expert < num_experts_ &&
      req.victim_slot >= 0 && req.victim_slot < physical_slots_) {
    decode_state_->pinned_slot_table[req.evicted_expert] = -1;
  }
  decode_state_->pinned_slot_table[req.candidate] = req.target_slot;

  cudaError_t copy_err = cudaMemcpyAsync(dst_table, decode_state_->pinned_slot_table,
                                         static_cast<size_t>(num_experts_) * sizeof(int),
                                         cudaMemcpyHostToDevice, promo_stream_);
  if (copy_err == cudaSuccess) {
    copy_err = cudaStreamSynchronize(promo_stream_);
  }
  if (copy_err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    std::memcpy(decode_state_->pinned_slot_table, expert_slot_.data(),
                static_cast<size_t>(num_experts_) * sizeof(int));
    static_cast<void>(cudaMemcpyAsync(dst_table, decode_state_->pinned_slot_table,
                                      static_cast<size_t>(num_experts_) * sizeof(int),
                                      cudaMemcpyHostToDevice, promo_stream_));
    static_cast<void>(cudaStreamSynchronize(promo_stream_));
    async_error_message_ = std::string("QMoEOffload cross-layer promotion slot-table copy failed: ") +
                           cudaGetErrorString(copy_err);
    async_failed_.store(true, std::memory_order_release);
    if (decode_state_->invocation_rec) {
      decode_state_->invocation_rec->MarkFailed(async_error_message_);
    }
    return false;
  }

  if (req.evicted_expert >= 0 && req.evicted_expert < num_experts_ &&
      req.victim_slot >= 0 && req.victim_slot < physical_slots_) {
    expert_slot_[req.evicted_expert] = -1;
    slot_expert_[req.victim_slot] = -1;
  }
  slot_expert_[req.target_slot] = req.candidate;
  expert_slot_[req.candidate] = req.target_slot;
  if (async_work_ && req.candidate >= 0 && req.candidate < static_cast<int>(async_work_->expert_routes.size())) {
    async_work_->expert_routes[req.candidate].clear();
  }
  ++placement_epoch_;
  ++resident_promoted_;
  slot_table_dirty_ = false;
  return true;
}

int QMoEOffload::LaunchDeferredMergeStatic(void* ctx, cudaStream_t stream, void* shared_out_ptr, int trigger) {
  if (!ctx) return -1;
  return static_cast<const QMoEOffload*>(ctx)->LaunchDeferredMerge(stream, shared_out_ptr, trigger);
}

int QMoEOffload::LaunchDeferredMerge(cudaStream_t stream, void* shared_out_ptr, int trigger) const {
  if (!decode_state_) return -1;
  auto* shared_out = reinterpret_cast<__nv_bfloat16*>(shared_out_ptr);
  const int tile_rows = decode_state_->deferred_tile_rows;
  const int routes = decode_state_->deferred_routes;
  const int n_peers = static_cast<int>(peer_devices_.size());
  const volatile uint64_t* peer_done_ptr =
      (HasPeerDecode() && n_peers > 0 && decode_state_->d_pinned_on_peer[0] != nullptr)
          ? decode_state_->peer_doorbell_done_host
          : nullptr;
  if (fuse_merge_finalize_ && (hidden_size_ & 7) == 0 && k_ <= 16) {
    const cudaError_t err = LaunchQMoEOffloadMergeFinalizeCombine(
        decode_state_->deferred_wave_output,
        decode_state_->deferred_host_result,
        decode_state_->deferred_hit_flag,
        decode_state_->deferred_scales,
        decode_state_->deferred_routed_out,
        shared_out,
        hidden_size_,
        tile_rows,
        static_cast<int>(k_),
        stream,
        decode_state_->doorbell_seq_dev,
        decode_state_->doorbell_done_host,
        trigger,
        peer_done_ptr,
        n_peers);
    return err == cudaSuccess ? 0 : -1;
  }
  cudaError_t err = LaunchQMoEOffloadMerge(
      decode_state_->deferred_wave_output,
      decode_state_->deferred_host_result,
      decode_state_->deferred_hit_flag,
      decode_state_->deferred_contributions,
      routes,
      hidden_size_,
      tile_rows,
      static_cast<int>(k_),
      stream,
      decode_state_->doorbell_seq_dev,
      decode_state_->doorbell_done_host,
      peer_done_ptr,
      n_peers);
  if (err != cudaSuccess) return -1;
  const ck::MOEParallelismConfig parallelism;
  ck::finalizeMoeRoutingKernelLauncher<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
      decode_state_->deferred_contributions,
      decode_state_->deferred_routed_out,
      nullptr,
      decode_state_->deferred_scales,
      decode_state_->deferred_identity,
      nullptr,
      decode_state_->deferred_identity,
      nullptr,
      tile_rows,
      hidden_size_,
      static_cast<int>(k_),
      routes,
      parallelism,
      false,
      stream);
  if (cudaGetLastError() != cudaSuccess) return -1;
  if (shared_out != nullptr) {
    err = LaunchQMoESharedExpertCombine(
        shared_out, decode_state_->deferred_routed_out, tile_rows * hidden_size_, trigger, stream);
    if (err != cudaSuccess) return -1;
  }
  return 0;
}

Status QMoEOffload::StepBetweenRuns(cudaStream_t stream) const {
  if (cpu_timing_ && layer_index_ == 0) {
    g_step_start_ns.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
        std::memory_order_relaxed);
  }
  ORT_RETURN_IF(async_failed_.load(std::memory_order_acquire),
                "QMoEOffload async CPU expert path failed earlier: ", async_error_message_);
  ORT_RETURN_IF(decode_state_ && !decode_state_->pinned,
                "QMoEOffload persistent decode pinned buffers were reclaimed; captured CUDA graph is invalid and must be recaptured before replay.");
  // A captured graph replays without ComputeShared, so a prefill's device loan is returned here, before any launch.
  // The return is a no-op once the loan is gone.
  if (stream_lookahead_ && stream_lookahead_->Loaned()) ReturnStreamLookahead();
  const bool new_turn_env =
      (!IsInQMoEWarmup(session_controller_.get()) &&
       ConsumeQMoEPrefillNewTurn(session_controller_.get()));
  if (layer_index_ == 0 && !IsInQMoEWarmup(session_controller_.get())) {
    MaybeTrimPostWarmupWorkingSet(session_controller_.get());
  }
  if (g_prefill_dma_active.load(std::memory_order_acquire) || new_turn_env) {
    if (new_turn_env) {
      const int next_prompt_tokens = QMoEPrefillTotalTokens(session_controller_.get(), 0);
      g_step_prefill_remaining_tokens.store(std::max(0, next_prompt_tokens), std::memory_order_release);
    }
    FinalizeQMoEPrefillAndSeedDecode(device_id_, stream, session_controller_.get());
  }
  const int64_t rem_prefill = g_step_prefill_remaining_tokens.load(std::memory_order_acquire);
  const bool in_step_prefill = (rem_prefill > 0);
  if (in_step_prefill && layer_index_ == 47) {
    const int step_rows =
        (decode_state_ && decode_state_->doorbell_tile_rows_host && *decode_state_->doorbell_tile_rows_host > 0)
            ? static_cast<int>(*decode_state_->doorbell_tile_rows_host)
            : std::max(4, async_max_tokens_);
    g_step_prefill_remaining_tokens.store(std::max<int64_t>(0, rem_prefill - step_rows), std::memory_order_release);
  }
#if defined(_WIN32)
  const int default_cross_layer_promo = 0;
#else
  const int default_cross_layer_promo = 0;
#endif
  const bool cross_layer_promo =
      doorbell_enabled_ && spare_slots_ > 0 && bg_promo_stream_ &&
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_CROSS_LAYER_PROMO", default_cross_layer_promo) == 1;
  const bool prev_doorbell_in_flight =
      doorbell_enabled_ && decode_state_ && decode_state_->doorbell_done_host &&
      (*decode_state_->doorbell_done_host < decode_state_->launched_seq);
  const bool should_promote_step =
      !in_step_prefill && !prev_doorbell_in_flight &&
      (!doorbell_enabled_ || !decode_state_ || last_promoted_async_seq_ < async_launched_seq_);
  if (!shared_primary_cache_ && resident_slots_ > 0 && !IsInQMoEWarmup(session_controller_.get()) &&
      async_work_ && !cross_layer_promo && should_promote_step) {
    last_promoted_async_seq_ = async_launched_seq_;
    if (decode_state_) {
      decode_state_->last_promoted_seq = decode_state_->launched_seq;
    }
    if (sync_routes_pending_) {
      ORT_RETURN_IF_ERROR(PromoteResident(stream, last_cold_routes_));
      sync_routes_pending_ = false;
    } else {
      InlinedVector<InlinedVector<int>> snap_routes;
      {
        std::lock_guard<std::mutex> score_lk(score_mutex_);
        snap_routes = async_work_->expert_routes;
      }
      ORT_RETURN_IF_ERROR(PromoteResident(stream, snap_routes));
    }
    if (slot_table_dirty_) {
      int* dst_table = CurrentSlotTableDev();
      if (owned_layer_cache_) {
        std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
        owned_layer_cache_->slot_table_dev_ptr = dst_table;
      }
      const int* src_table = expert_slot_.data();
      if (decode_state_ && decode_state_->pinned_slot_table) {
        std::memcpy(decode_state_->pinned_slot_table, expert_slot_.data(),
                    SafeInt<size_t>(num_experts_) * sizeof(int));
        src_table = decode_state_->pinned_slot_table;
      }
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(dst_table, src_table,
                                           SafeInt<size_t>(num_experts_) * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
      slot_table_dirty_ = false;
    }
  }
  if (doorbell_enabled_ && decode_state_ && decode_state_->registered_with_doorbell) {
    if (session_controller_ && decode_state_->invocation_rec && decode_state_->tile) {
      auto& inv = decode_state_->invocation_rec;
      {
        std::lock_guard<std::mutex> lk(inv->mutex);
        inv->cpu_done = false;
        inv->completed = false;
        inv->failed = false;
        inv->error_message.clear();
        inv->commit_observation = nullptr;
      }
      inv->main_stream = stream;
      inv->has_main_stream = true;
      decode_state_->tile->staged_for_run_end = true;
      inv->drain_device = [this, stream, inv]() -> common::Status {
        cudaError_t err = stream ? cudaStreamSynchronize(stream) : cudaSuccess;
        if (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host) {
          while (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host &&
                 !async_failed_.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
        }
        if (inv) {
          std::unique_lock<std::mutex> lk(inv->mutex);
          inv->cv.wait_for(lk, std::chrono::seconds(60), [&] {
            return inv->cpu_done || inv->failed || async_failed_.load(std::memory_order_acquire) ||
                   (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host &&
                    *decode_state_->doorbell_done_host >= *decode_state_->doorbell_req_host);
          });
        }
        if (err != cudaSuccess) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload doorbell stream sync failed: ", cudaGetErrorString(err));
        }
        if (async_failed_.load(std::memory_order_acquire)) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload doorbell CPU expert path failed: ", async_error_message_);
        }
        return common::Status::OK();
      };
      session_controller_->RegisterInvocation(inv);
    }
    ++decode_state_->launched_seq;
    ++async_launched_seq_;
    DoorbellService::Instance().NotifyPending(1);
  }
  if (cpu_timing_ && layer_index_ == 47) {
    g_step_end_ns.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
        std::memory_order_relaxed);
  }
  return Status::OK();
}

size_t QMoEOffload::LendResidentSlab() const {
  if (!nvfp4_mode_ || resident_slots_ <= 0 || resident_slab_bytes_ == 0 || !resident_slab_) {
    return 0;
  }
  if (vmm_resident_slab_) {
    if (vmm_lent_target_slots_ < physical_slots_) {
      vmm_lent_target_slots_ = physical_slots_;
    }
    return EvictElasticBytes(vmm_resident_slab_->MappedBytes());
  }
  if (promo_stream_) {
    static_cast<void>(cudaStreamSynchronize(promo_stream_));
  }
  if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
    for (const auto& p : pending_promotions_) {
      if (p.holds_store_lease) {
        file_expert_store_.ReleaseLease(p.candidate);
      }
    }
  }
  pending_promotions_.clear();
  if (owned_layer_cache_) {
    std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
    owned_layer_cache_->slab_ptr = nullptr;
  }
  // Captured decode graphs reference this slab. Invalidate them before the storage is released so that
  // neither CUDA provider replays a graph against freed memory.
  if (session_controller_) {
    session_controller_->BumpGraphGeneration();
  }
  last_slab_ptr_ = resident_slab_.get();
  resident_slab_.reset();
  slot_expert_.assign(physical_slots_, -1);
  expert_slot_.assign(num_experts_, -1);
  slot_table_dirty_ = true;
  return resident_slab_bytes_;
}

Status QMoEOffload::TryEvictElasticBytesImpl(size_t min_bytes_to_free, int32_t logical_target,
                                             size_t& out_freed) const noexcept {
  out_freed = 0;
  try {
    const bool logical = logical_target >= 0;
    if (shared_primary_cache_ || !vmm_resident_slab_ || (!logical && min_bytes_to_free == 0) || !slot_table_dev_) {
      return Status::OK();
    }
    // An aliased tail's pages stay mapped by the device lookahead, so unmapping them here would free nothing.
    if (!logical && elastic_tail_aliased_) return Status::OK();
    if (v4_planned_mode_ &&
        v4_policy_.cpu_execution == onnxruntime::moe_offload::CpuExecutionMode::kDisabled &&
        stream_rows_ <= 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload elastic eviction requires GPU streaming when cpu_execution='disabled'.");
    }
    const auto choose_target = [&]() -> int32_t {
      return logical ? std::clamp<int32_t>(logical_target, vmm_resident_slab_->MinSlots(), physical_slots_)
                     : vmm_resident_slab_->ChooseTargetSlotsForFreeBytes(min_bytes_to_free);
    };
    if (choose_target() >= physical_slots_) {
      return Status::OK();
    }
    DoorbellService::Instance().WaitForNodeIdle(this);
    DoorbellService::Instance().CancelPendingPromo(this);

    int prev_dev = -1;
    const bool have_prev = (device_id_ >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess);
    const bool restore_dev = have_prev && prev_dev != device_id_;
    if (device_id_ >= 0 && (!have_prev || prev_dev != device_id_)) {
      cudaError_t dev_err = cudaSetDevice(device_id_);
      if (dev_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload cudaSetDevice failed: ", cudaGetErrorString(dev_err));
      }
    }
    auto restore_guard = gsl::finally([prev_dev, restore_dev]() {
      if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    });

    if (promo_stream_) {
      cudaError_t sync_err = cudaStreamSynchronize(promo_stream_);
      if (sync_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                               "QMoEOffload promo_stream sync failed before eviction: ",
                               cudaGetErrorString(sync_err));
      }
    }
    cudaError_t dev_sync_err = cudaDeviceSynchronize();
    if (dev_sync_err != cudaSuccess) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload device sync failed before eviction: ",
                             cudaGetErrorString(dev_sync_err));
    }

    const int old_res = resident_slots_;
    const int32_t target_phys = choose_target();
    if (target_phys >= physical_slots_) return Status::OK();

    InlinedVector<int> next_slot_expert = slot_expert_;
    InlinedVector<int> next_expert_slot = expert_slot_;

    const int new_res_cap = std::max(0, static_cast<int>(target_phys) - spare_slots_ - dummy_slots_);
    for (int s = target_phys; s < physical_slots_; ++s) {
      const int exp = next_slot_expert[s];
      if (exp >= 0 && exp < num_experts_) {
        next_expert_slot[exp] = -1;
      }
      next_slot_expert[s] = -1;
    }
    // Preserve `spare_slots_` empty slots inside `[0, target_phys)` when prior promotions filled spare slots.
    int occupied = 0;
    for (int s = 0; s < target_phys; ++s) {
      if (next_slot_expert[s] >= 0) ++occupied;
    }
    while (occupied > new_res_cap) {
      int victim_s = -1;
      float worst_score = std::numeric_limits<float>::infinity();
      for (int s = std::max(0, core_resident_slots_); s < target_phys; ++s) {
        const int exp = next_slot_expert[s];
        if (exp >= 0 && exp < num_experts_) {
          const float sc = expert_score_[exp];
          if (sc <= worst_score) {
            worst_score = sc;
            victim_s = s;
          }
        }
      }
      if (victim_s < 0) break;
      const int v_exp = next_slot_expert[victim_s];
      next_expert_slot[v_exp] = -1;
      next_slot_expert[victim_s] = -1;
      --occupied;
    }

    int* dst_table = CurrentSlotTableDev();
    if (!dst_table) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload missing device slot table during eviction.");
    }
    cudaError_t copy_err = cudaMemcpy(dst_table, next_expert_slot.data(),
                                      static_cast<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice);
    if (copy_err != cudaSuccess) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload device slot-table upload failed before eviction: ",
                             cudaGetErrorString(copy_err));
    }

    if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
      for (const auto& p : pending_promotions_) {
        if (p.holds_store_lease) file_expert_store_.ReleaseLease(p.candidate);
      }
    }
    pending_promotions_.clear();

    slot_expert_ = std::move(next_slot_expert);
    expert_slot_ = std::move(next_expert_slot);

    bool all_unmapped = true;
    const size_t freed = logical ? 0 : vmm_resident_slab_->ShrinkToSlots(target_phys, &all_unmapped);
    physical_slots_ = logical ? target_phys : vmm_resident_slab_->ActiveSlots();
    if (logical) elastic_tail_loaned_ = true;
    resident_slots_ = std::max(0, physical_slots_ - spare_slots_ - dummy_slots_);
    base_resident_slots_ = resident_slots_;
    ++placement_epoch_;
    slot_table_dirty_ = false;
    if (owned_layer_cache_) {
      std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
      owned_layer_cache_->resident_slots = resident_slots_;
      owned_layer_cache_->physical_slots = physical_slots_;
    }
    if (old_res >= num_experts_ && resident_slots_ < num_experts_ && session_controller_) {
      session_controller_->BumpGraphGeneration();
    }
    out_freed = freed;
    if (!all_unmapped) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload VMM unmap failed on one or more pages; retained mapped handles.");
    }
    return Status::OK();
  } catch (const std::exception& ex) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload TryEvictElasticBytes exception: ", ex.what());
  } catch (...) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload TryEvictElasticBytes unknown exception.");
  }
}

size_t QMoEOffload::EvictElasticBytes(size_t min_bytes_to_free) const noexcept {
  size_t freed = 0;
  static_cast<void>(TryEvictElasticBytes(min_bytes_to_free, freed));
  return freed;
}

Status QMoEOffload::TryRestoreElasticBytes(size_t& out_restored, int target_slots) const noexcept {
  out_restored = 0;
  // The default restores the full tail; a lookahead return passes the slot count from before its loan.
  const int restore_target = target_slots >= 0 ? std::min(target_slots, max_physical_slots_) : max_physical_slots_;
  try {
    if (shared_primary_cache_ || !vmm_resident_slab_ || !slot_table_dev_) {
      return Status::OK();
    }
    // The device lookahead holds the tail until ReturnStreamLookahead clears the loan.
    if (elastic_tail_loaned_) return Status::OK();
    if (physical_slots_ >= restore_target && vmm_resident_slab_->EvictedBytes() == 0) {
      return Status::OK();
    }
    vmm_lent_target_slots_ = 0;
    DoorbellService::Instance().WaitForNodeIdle(this);
    DoorbellService::Instance().CancelPendingPromo(this);

    int prev_dev = -1;
    const bool have_prev = (device_id_ >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess);
    const bool restore_dev = have_prev && prev_dev != device_id_;
    if (device_id_ >= 0 && (!have_prev || prev_dev != device_id_)) {
      cudaError_t dev_err = cudaSetDevice(device_id_);
      if (dev_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload cudaSetDevice failed: ", cudaGetErrorString(dev_err));
      }
    }
    auto restore_guard = gsl::finally([prev_dev, restore_dev]() {
      if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    });

    if (promo_stream_) {
      cudaError_t sync_err = cudaStreamSynchronize(promo_stream_);
      if (sync_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                               "QMoEOffload promo_stream sync failed before restore: ",
                               cudaGetErrorString(sync_err));
      }
    }
    if (!promo_stream_) {
      int least_prio = 0, greatest_prio = 0;
      if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
        static_cast<void>(cudaStreamCreateWithPriority(&promo_stream_, cudaStreamNonBlocking, least_prio));
      } else {
        static_cast<void>(cudaStreamCreateWithFlags(&promo_stream_, cudaStreamNonBlocking));
      }
    }
    if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
      for (const auto& p : pending_promotions_) {
        if (p.holds_store_lease) file_expert_store_.ReleaseLease(p.candidate);
      }
    }
    pending_promotions_.clear();

    const size_t before_bytes = vmm_resident_slab_->MappedBytes();
    const int old_phys = physical_slots_;
    const int grown = vmm_resident_slab_->GrowToSlots(restore_target);
    if (grown <= old_phys) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload VMM GrowToSlots failed to grow past ", old_phys, " slots.");
    }

    if (static_cast<int>(slot_expert_.size()) < max_physical_slots_) {
      slot_expert_.resize(max_physical_slots_, -1);
    }
    physical_slots_ = grown;
    resident_slots_ = std::max(0, grown - spare_slots_ - dummy_slots_);
    base_resident_slots_ = resident_slots_;
    Status copy_status = Status::OK();
    if (!host_complement_mode_ && promo_stream_ != nullptr && !elastic_restore_empty_) {
      int occupied = 0;
      for (int s = 0; s < grown; ++s) {
        if (slot_expert_[s] >= 0) ++occupied;
      }
      const int fill_start = std::max(old_phys, core_resident_slots_ + spare_slots_);
      std::vector<int> exps_to_copy;
      std::vector<int> slots_to_copy;
      if (deterministic_replay_) {
        // Refill the elastic tail with the admitted initial experts in their original slots so a shrink/grow cycle
        // restores the same GPU/CPU placement (and therefore bit-identical outputs).
        for (int idx = core_resident_slots_; idx < resident_slots_ && occupied < resident_slots_; ++idx) {
          const int s = idx + spare_slots_;
          if (s < fill_start || s >= grown || slot_expert_[s] >= 0) continue;
          const int cand = (static_cast<size_t>(idx) < initial_experts_.size()) ? initial_experts_[idx] : idx;
          if (cand >= 0 && cand < num_experts_ && expert_slot_[cand] < 0 &&
              (peer_expert_slot_.empty() || peer_expert_slot_[cand] < 0)) {
            exps_to_copy.push_back(cand);
            slots_to_copy.push_back(s);
            slot_expert_[s] = cand;
            expert_slot_[cand] = s;
            ++occupied;
          }
        }
      } else {
        size_t rank_cursor = 0;
        for (int s = fill_start; s < grown && occupied < resident_slots_; ++s) {
          if (slot_expert_[s] >= 0) continue;
          while (rank_cursor < ranked_experts_.size()) {
            const int cand = ranked_experts_[rank_cursor++];
            if (cand >= 0 && cand < num_experts_ && expert_slot_[cand] < 0 &&
                (peer_expert_slot_.empty() || peer_expert_slot_[cand] < 0)) {
              exps_to_copy.push_back(cand);
              slots_to_copy.push_back(s);
              slot_expert_[s] = cand;
              expert_slot_[cand] = s;
              ++occupied;
              break;
            }
          }
        }
      }
      if (!exps_to_copy.empty()) {
        try {
          BatchCopyExpertsToResidentSlots(exps_to_copy.data(), slots_to_copy.data(),
                                          static_cast<int>(exps_to_copy.size()), promo_stream_);
          cudaError_t sync_err = cudaStreamSynchronize(promo_stream_);
          if (sync_err != cudaSuccess) {
            for (size_t i = 0; i < exps_to_copy.size(); ++i) {
              expert_slot_[exps_to_copy[i]] = -1;
              slot_expert_[slots_to_copy[i]] = -1;
            }
            copy_status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                          "QMoEOffload restore expert upload failed: ",
                                          cudaGetErrorString(sync_err));
          }
        } catch (const std::exception& ex) {
          for (size_t i = 0; i < exps_to_copy.size(); ++i) {
            expert_slot_[exps_to_copy[i]] = -1;
            slot_expert_[slots_to_copy[i]] = -1;
          }
          copy_status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload restore expert copy failed: ", ex.what());
        } catch (...) {
          for (size_t i = 0; i < exps_to_copy.size(); ++i) {
            expert_slot_[exps_to_copy[i]] = -1;
            slot_expert_[slots_to_copy[i]] = -1;
          }
          copy_status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload restore expert copy failed.");
        }
      }
      if (host_slot_table_dirty_ && file_expert_store_.IsInitialized()) {
        file_expert_store_.SnapshotExpertToSlot(file_store_expert_slot_.data(), num_experts_);
        if (int* dst_table = CurrentSlotTableDev()) {
          if (cudaMemcpy(dst_table + num_experts_, file_store_expert_slot_.data(),
                         static_cast<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess) {
            host_slot_table_dirty_ = false;
          }
        }
      }
    }
    bool table_uploaded = false;
    if (int* dst_table = CurrentSlotTableDev()) {
      cudaError_t copy_err = cudaMemcpy(dst_table, expert_slot_.data(),
                                        static_cast<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice);
      if (copy_err == cudaSuccess) {
        table_uploaded = true;
      } else if (copy_status.IsOK()) {
        copy_status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                      "QMoEOffload restore slot-table upload failed: ",
                                      cudaGetErrorString(copy_err));
      }
    }
    ++placement_epoch_;
    slot_table_dirty_ = !table_uploaded;
    if (owned_layer_cache_) {
      std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
      owned_layer_cache_->resident_slots = resident_slots_;
      owned_layer_cache_->physical_slots = physical_slots_;
    }
    // Captured graphs read the slot table and the slab at fixed addresses, so they stay valid when a loan's return gives a
    // partially resident node its slots back. Dropping them would recapture after every long prompt.
    const bool graphs_stay_valid = target_slots >= 0 && resident_slots_ < num_experts_;
    if (session_controller_ && !graphs_stay_valid) {
      session_controller_->BumpGraphGeneration();
    }
    const size_t after_bytes = vmm_resident_slab_->MappedBytes();
    out_restored = after_bytes >= before_bytes ? (after_bytes - before_bytes) : 0;
    if (copy_status.IsOK() && grown < restore_target) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload VMM partially restored ", grown, " of ", restore_target, " slots.");
    }
    return copy_status;
  } catch (const std::exception& ex) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload TryRestoreElasticBytes exception: ", ex.what());
  } catch (...) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload TryRestoreElasticBytes unknown exception.");
  }
}

size_t QMoEOffload::RestoreElasticBytes() const noexcept {
  size_t restored = 0;
  static_cast<void>(TryRestoreElasticBytes(restored));
  return restored;
}

size_t QMoEOffload::ReclaimDecodeExtension() const {
  if (!nvfp4_mode_ || decode_extension_slots_ <= 0 || resident_slots_ <= base_resident_slots_) {
    return 0;
  }
  if (promo_stream_) {
    static_cast<void>(cudaStreamSynchronize(promo_stream_));
  }
  if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
    for (const auto& p : pending_promotions_) {
      if (p.holds_store_lease) {
        file_expert_store_.ReleaseLease(p.candidate);
      }
    }
  }
  pending_promotions_.clear();
  const size_t old_bytes = resident_slab_bytes_;
  decode_extension_slots_ = 0;
  resident_slots_ = base_resident_slots_;
  physical_slots_ = resident_slots_ + spare_slots_ + dummy_slots_;
  size_t slab_bytes = 0;
  for (size_t bank = 0; bank < resident_bank_bytes_.size(); ++bank) {
    resident_bank_offsets_[bank] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * physical_slots_, slab_bytes);
  }
  resident_slab_bytes_ = slab_bytes;
  if (session_controller_) {
    session_controller_->BumpGraphGeneration();
  }
  last_slab_ptr_ = resident_slab_.get();
  resident_slab_.reset();
  slot_expert_.assign(physical_slots_, -1);
  expert_slot_.assign(num_experts_, -1);
  slot_table_dirty_ = true;
  if (owned_layer_cache_) {
    std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
    owned_layer_cache_->resident_slots = resident_slots_;
    owned_layer_cache_->physical_slots = physical_slots_;
    owned_layer_cache_->bank_offsets = resident_bank_offsets_;
    owned_layer_cache_->slab_ptr = nullptr;
  }
  return old_bytes > slab_bytes ? (old_bytes - slab_bytes) : 0;
}

void QMoEOffload::RestoreDecodeExtensionConfig() const {
  if (!nvfp4_mode_ || configured_decode_extension_slots_ <= 0 ||
      decode_extension_slots_ == configured_decode_extension_slots_) {
    return;
  }
  if (promo_stream_) {
    static_cast<void>(cudaStreamSynchronize(promo_stream_));
  }
  if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
    for (const auto& p : pending_promotions_) {
      if (p.holds_store_lease) {
        file_expert_store_.ReleaseLease(p.candidate);
      }
    }
  }
  pending_promotions_.clear();
  decode_extension_slots_ = configured_decode_extension_slots_;
  resident_slots_ = base_resident_slots_ + decode_extension_slots_;
  physical_slots_ = resident_slots_ + spare_slots_ + dummy_slots_;
  size_t slab_bytes = 0;
  for (size_t bank = 0; bank < resident_bank_bytes_.size(); ++bank) {
    resident_bank_offsets_[bank] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * physical_slots_, slab_bytes);
  }
  resident_slab_bytes_ = slab_bytes;
  if (session_controller_) {
    session_controller_->BumpGraphGeneration();
  }
  last_slab_ptr_ = resident_slab_.get();
  resident_slab_.reset();
  slot_expert_.assign(physical_slots_, -1);
  expert_slot_.assign(num_experts_, -1);
  slot_table_dirty_ = true;
  if (owned_layer_cache_) {
    std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
    owned_layer_cache_->resident_slots = resident_slots_;
    owned_layer_cache_->physical_slots = physical_slots_;
    owned_layer_cache_->bank_offsets = resident_bank_offsets_;
    owned_layer_cache_->slab_ptr = nullptr;
  }
}

uint8_t* QMoEOffload::EffectiveResidentSlabPtr() const noexcept {
  if (shared_primary_cache_) {
    return (shared_primary_cache_->owner != nullptr) ? shared_primary_cache_->slab_ptr : nullptr;
  }
  return resident_slab_.get();
}

const int* QMoEOffload::EffectiveSlotTableDev() const noexcept {
  if (shared_primary_cache_) {
    return (shared_primary_cache_->owner != nullptr) ? shared_primary_cache_->slot_table_dev_ptr : nullptr;
  }
  return CurrentSlotTableDev();
}

const InlinedVector<int>& QMoEOffload::EffectiveExpertSlot() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr &&
      shared_primary_cache_->expert_slot_ptr != nullptr) {
    return *shared_primary_cache_->expert_slot_ptr;
  }
  return expert_slot_;
}

const InlinedVector<int>& QMoEOffload::EffectiveSlotExpert() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) {
    return shared_primary_cache_->owner->slot_expert_;
  }
  return slot_expert_;
}

const std::array<size_t, 6>& QMoEOffload::EffectiveResidentBankOffsets() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) {
    return shared_primary_cache_->bank_offsets;
  }
  return resident_bank_offsets_;
}

int QMoEOffload::EffectivePhysicalSlots() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) {
    return shared_primary_cache_->physical_slots;
  }
  return physical_slots_;
}

int QMoEOffload::EffectiveMaxPhysicalSlots() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) {
    const auto* owner = shared_primary_cache_->owner;
    return std::max(owner->physical_slots_, owner->max_physical_slots_);
  }
  return std::max(physical_slots_, max_physical_slots_);
}

int QMoEOffload::EffectiveResidentSlots() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) {
    return shared_primary_cache_->resident_slots;
  }
  return resident_slots_;
}

bool QMoEOffload::AllExpertsMappedOnGpu() const noexcept {
  const QMoEOffload* owner = EffectiveScoreOwner();
  if (owner->physical_slots_ < num_experts_ || static_cast<int>(owner->expert_slot_.size()) < num_experts_) {
    return false;
  }
  for (int e = 0; e < num_experts_; ++e) {
    const int s = owner->expert_slot_[e];
    if (s < 0 || s >= owner->physical_slots_ ||
        (static_cast<size_t>(s) < owner->slot_expert_.size() && owner->slot_expert_[s] != e)) {
      return false;
    }
  }
  return true;
}

QMoEHostBankSignature QMoEOffload::BuildHostBankSignature() const noexcept {
  QMoEHostBankSignature sig{};
  sig.fc1_w = nvfp4_fc1_w_ ? nvfp4_fc1_w_->DataRaw() : nullptr;
  sig.fc2_w = nvfp4_fc2_w_ ? nvfp4_fc2_w_->DataRaw() : nullptr;
  sig.fc1_s = nvfp4_fc1_s_ ? nvfp4_fc1_s_->DataRaw() : nullptr;
  sig.fc2_s = nvfp4_fc2_s_ ? nvfp4_fc2_s_->DataRaw() : nullptr;
  sig.fc1_g = nvfp4_fc1_g_ ? nvfp4_fc1_g_->DataRaw() : nullptr;
  sig.fc2_g = nvfp4_fc2_g_ ? nvfp4_fc2_g_->DataRaw() : nullptr;
  sig.fc1_b = nvfp4_fc1_b_ ? nvfp4_fc1_b_->DataRaw() : nullptr;
  sig.fc2_b = nvfp4_fc2_b_ ? nvfp4_fc2_b_->DataRaw() : nullptr;
  sig.expert_blocks = expert_blocks_ ? expert_blocks_->DataRaw() : nullptr;
  return sig;
}

qmoe_shared::FileExpertStore& QMoEOffload::EffectiveFileExpertStore() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->file_store_ptr != nullptr) {
    return *shared_primary_cache_->file_store_ptr;
  }
  return file_expert_store_;
}

bool QMoEOffload::EffectiveHasBoundedHostCache() const noexcept {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) {
    return shared_primary_cache_->owner->host_cache_bytes_ > 0 &&
           shared_primary_cache_->file_store_ptr != nullptr &&
           shared_primary_cache_->file_store_ptr->IsInitialized();
  }
  return host_cache_bytes_ > 0 && file_expert_store_.IsInitialized();
}

bool QMoEOffload::CanRunFullGpuFastPath(int64_t rows) const noexcept {
  if (!nvfp4_mode_ || mxfp4_mode_ || int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) return false;
  if (sm_ < 89 || !is_bf16_ || (hidden_size_ % 128) != 0 || (inter_size_ % 128) != 0) return false;
  if (rows <= 0 || rows > max_sync_tile_tokens_ || rows * k_ > 65536) return false;
  if (EffectiveResidentSlots() < num_experts_ || EffectiveResidentSlabPtr() == nullptr) return false;
  const QMoEOffload* owner = EffectiveScoreOwner();
  if (!owner->pending_promotions_.empty() || owner->slot_table_dirty_ || !owner->AllExpertsMappedOnGpu()) return false;
  const size_t routes = static_cast<size_t>(rows) * static_cast<size_t>(k_);
  const size_t est_gpu =
      5u * ((routes * sizeof(int) + 255u) & ~size_t{255u}) +
      ((routes * static_cast<size_t>(hidden_size_) * sizeof(uint16_t) + 255u) & ~size_t{255u}) +
      ((routes * static_cast<size_t>(inter_size_) * sizeof(uint16_t) + 255u) & ~size_t{255u}) + 4096u;
  return est_gpu <= shared_gpu_limit_;
}

bool QMoEOffload::TryGetFullResidentNvfp4View(FullResidentNvfp4View* out) const noexcept {
  if (!out || !nvfp4_mode_ || mxfp4_mode_ || int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) return false;
  if (nvfp4_fc1_b_ != nullptr || nvfp4_fc2_b_ != nullptr || fc2_bias_gpu_ != nullptr || min_expert_weight_ > 0.0f) {
    return false;
  }
  if (EffectiveResidentSlots() < num_experts_) return false;
  const uint8_t* slab = EffectiveResidentSlabPtr();
  const int* slot_table = EffectiveSlotTableDev();
  if (!slab || !slot_table) return false;
  const QMoEOffload* owner = EffectiveScoreOwner();
  if (!owner->pending_promotions_.empty() || owner->slot_table_dirty_ || !owner->AllExpertsMappedOnGpu()) return false;
  const auto& offs = EffectiveResidentBankOffsets();
  out->fc1_w = slab + offs[0];
  out->fc2_w = slab + offs[1];
  out->fc1_s = slab + offs[2];
  out->fc2_s = slab + offs[3];
  out->fc1_g = reinterpret_cast<const float*>(slab + offs[4]);
  out->fc2_g = reinterpret_cast<const float*>(slab + offs[5]);
  out->slot_table_dev = slot_table;
  return true;
}

const void* QMoEOffload::EffectiveResidentFc1BiasPtr() const noexcept {
  const QMoEOffload* src = (shared_primary_cache_ && shared_primary_cache_->owner != nullptr)
                               ? shared_primary_cache_->owner
                               : this;
  return src->resident_fc1_bias_slab_ ? src->resident_fc1_bias_slab_.get() : nullptr;
}

const QMoEOffload* QMoEOffload::EffectiveScoreOwner() const noexcept {
  return (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) ? shared_primary_cache_->owner : this;
}

void QMoEOffload::LaunchOffloadRouterTopK(const Tensor* router, const Tensor* router_bias_opt,
                                          size_t row_offset, int tile_rows, float* scales, int* indices,
                                          float softmax_min_w, cudaStream_t stream) const {
  auto dtype_code = [](const Tensor* t) -> int {
    if (!t || t->IsDataType<float>()) return 0;
    if (t->IsDataType<MLFloat16>()) return 1;
    return 2;
  };
  const size_t elem_off = SafeInt<size_t>(row_offset) * static_cast<size_t>(num_experts_);
  const void* router_ptr =
      static_cast<const uint8_t*>(router->DataRaw()) + elem_off * router->DataType()->Size();
  if (routing_type_ == 1) {
    LaunchSigmoidBiasTopK(
        router_ptr, dtype_code(router),
        router_bias_opt ? router_bias_opt->DataRaw() : nullptr,
        dtype_code(router_bias_opt),
        scales, indices, tile_rows, num_experts_, static_cast<int>(k_),
        normalize_routing_weights_, routed_scaling_factor_, stream,
        softmax_min_w, renorm_after_prune_);
  } else if (router->IsDataType<float>()) {
    LaunchSoftmaxTopK(reinterpret_cast<const float*>(router_ptr), scales, indices, tile_rows, num_experts_,
                      static_cast<int>(k_), normalize_routing_weights_, stream,
                      softmax_min_w, renorm_after_prune_);
  } else if (router->IsDataType<BFloat16>()) {
    LaunchSoftmaxTopK(reinterpret_cast<const __nv_bfloat16*>(router_ptr), scales, indices, tile_rows, num_experts_,
                      static_cast<int>(k_), normalize_routing_weights_, stream,
                      softmax_min_w, renorm_after_prune_);
  } else {
    LaunchSoftmaxTopK(reinterpret_cast<const half*>(router_ptr), scales, indices, tile_rows, num_experts_,
                      static_cast<int>(k_), normalize_routing_weights_, stream,
                      softmax_min_w, renorm_after_prune_);
  }
}

void QMoEOffload::SyncPrefillSlotTables(cudaStream_t stream) const {
  if (shared_primary_cache_ && shared_primary_cache_->owner != nullptr) {
    shared_primary_cache_->owner->SyncPrefillSlotTables(stream);
    return;
  }
  if (!nvfp4_mode_ || !slot_table_dev_) return;
  if (!pending_promotions_.empty()) {
    if (promo_stream_) {
      static_cast<void>(cudaStreamSynchronize(promo_stream_));
    }
    InlinedVector<int32_t> evicted_to_prefetch;
    for (const auto& p : pending_promotions_) {
      if (p.evicted_expert >= 0 && p.victim_slot >= 0) {
        expert_slot_[p.evicted_expert] = -1;
        slot_expert_[p.victim_slot] = -1;
      }
      slot_expert_[p.target_slot] = p.candidate;
      expert_slot_[p.candidate] = p.target_slot;
      if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
        if (p.holds_store_lease) {
          file_expert_store_.ReleaseLease(p.candidate);
        }
        if (host_cache_bytes_ > 0) {
          if (!SwapHostCandidateForVictim(p.candidate, p.evicted_expert, p.victim_slot,
                                          promo_stream_ ? promo_stream_ : stream)) {
            file_expert_store_.Evict(p.candidate);
            if (p.evicted_expert >= 0) {
              evicted_to_prefetch.push_back(static_cast<int32_t>(p.evicted_expert));
            }
          }
          host_slot_table_dirty_ = true;
        }
      }
    }
    if (!evicted_to_prefetch.empty()) {
      file_expert_store_.Prefetch(evicted_to_prefetch.data(), evicted_to_prefetch.size(), ++ssd_prefetch_gen_);
    }
    pending_promotions_.clear();
    slot_table_dirty_ = true;
  }
  if (host_cache_bytes_ > 0 && file_expert_store_.IsInitialized()) {
    // Decode demand reads can replace host slots without changing GPU placement. Prefill is
    // serialized with decode; drain the worker before publishing a fresh, stable snapshot.
    file_expert_store_.WaitPrefetchIdle();
    bool table_changed = host_slot_table_dirty_;
    if (resident_slab_ != nullptr &&
        file_expert_store_.CacheSlots() + static_cast<size_t>(base_resident_slots_) >=
            static_cast<size_t>(num_experts_)) {
      for (int e = 0; e < num_experts_; ++e) {
        if (expert_slot_[e] >= 0) {
          file_expert_store_.Evict(e);
        }
      }
      file_expert_store_.SnapshotExpertToSlot(file_store_expert_slot_.data(), num_experts_);
      bool any_missing = false;
      for (int e = 0; e < num_experts_; ++e) {
        if (expert_slot_[e] < 0 && file_store_expert_slot_[e] < 0) {
          qmoe_shared::ExpertBlockLease lease{};
          if (file_expert_store_.AcquireReady(e, &lease)) {
            file_expert_store_.ReleaseLease(e);
            any_missing = true;
          }
        }
      }
      if (any_missing) {
        file_expert_store_.SnapshotExpertToSlot(file_store_expert_slot_.data(), num_experts_);
        table_changed = true;
      }
    } else {
      InlinedVector<int32_t> latest_slots(static_cast<size_t>(num_experts_), -1);
      file_expert_store_.SnapshotExpertToSlot(latest_slots.data(), num_experts_);
      if (latest_slots != file_store_expert_slot_) {
        file_store_expert_slot_ = std::move(latest_slots);
        table_changed = true;
      }
    }
    if (table_changed) {
      int* dst_host_table = CurrentSlotTableDev() + num_experts_;
      if (stream) {
        CUDA_CALL_THROW(cudaMemcpyAsync(dst_host_table, file_store_expert_slot_.data(),
                                        SafeInt<size_t>(num_experts_) * sizeof(int),
                                        cudaMemcpyHostToDevice, stream));
      } else {
        CUDA_CALL_THROW(cudaMemcpy(dst_host_table, file_store_expert_slot_.data(),
                                   SafeInt<size_t>(num_experts_) * sizeof(int),
                                   cudaMemcpyHostToDevice));
      }
      host_slot_table_dirty_ = false;
    }
  }
  if (slot_table_dirty_) {
    int* dst_table = CurrentSlotTableDev();
    if (stream) {
      CUDA_CALL_THROW(cudaMemcpyAsync(dst_table, expert_slot_.data(),
                                      SafeInt<size_t>(num_experts_) * sizeof(int),
                                      cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CALL_THROW(cudaMemcpy(dst_table, expert_slot_.data(),
                                 SafeInt<size_t>(num_experts_) * sizeof(int),
                                 cudaMemcpyHostToDevice));
    }
    slot_table_dirty_ = false;
  }
}

void QMoEOffload::CopyExpertToTargetSlab(uint8_t* slab, const std::array<size_t, 6>& bank_offsets,
                                         uint8_t* fc1_bias_slab, int slot_cap,
                                         int expert, int slot, cudaStream_t stream,
                                         bool evict_host_cache) const {
  if (!slab || expert < 0 || expert >= num_experts_ || slot < 0 || slot >= slot_cap) return;
  const uint8_t* src_ptrs[6]{};
  qmoe_shared::ExpertBlockLease lease{};
  qmoe_shared::ScopedExpertLease cache_lease;
  bool acquired_from_cache = false;
  thread_local std::vector<uint8_t> direct_staging;
  if (host_cache_bytes_ > 0) {
    const std::array<size_t, 6> offsets{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                        nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales,
                                        nvfp4_layout_.fc1_global_scale, nvfp4_layout_.fc2_global_scale};
    if (cache_lease.TryAcquireCached(file_expert_store_, expert, &lease)) {
      acquired_from_cache = true;
      if (stream) {
        cache_lease.SetDeviceReadBarrier(&SynchronizeStreamBarrier, stream);
        cache_lease.MarkDeviceReadsQueued();
      }
      for (size_t b = 0; b < offsets.size(); ++b) src_ptrs[b] = lease.data + offsets[b];
    } else {
      if (direct_staging.size() < nvfp4_layout_.stride) direct_staging.resize(nvfp4_layout_.stride);
      ORT_ENFORCE(file_expert_store_.ReadExpertDirect(expert, direct_staging.data()),
                  "Cannot read expert for resident upload: ", expert);
      for (size_t b = 0; b < offsets.size(); ++b) src_ptrs[b] = direct_staging.data() + offsets[b];
    }
  } else if (expert_blocks_) {
    const size_t blk_off = SafeInt<size_t>(expert) * nvfp4_layout_.stride;
    const uint8_t* blk = expert_blocks_->Data<uint8_t>() + blk_off;
    src_ptrs[0] = blk + nvfp4_layout_.fc1_weights;
    src_ptrs[1] = blk + nvfp4_layout_.fc2_weights;
    src_ptrs[2] = blk + nvfp4_layout_.fc1_scales;
    src_ptrs[3] = blk + nvfp4_layout_.fc2_scales;
    src_ptrs[4] = blk + nvfp4_layout_.fc1_global_scale;
    src_ptrs[5] = blk + nvfp4_layout_.fc2_global_scale;
  } else {
    const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
    const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
    src_ptrs[0] = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[0]);
    src_ptrs[1] = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[1]);
    src_ptrs[2] = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[2]);
    src_ptrs[3] = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[3]);
    src_ptrs[4] = reinterpret_cast<const uint8_t*>(fc1_g_base + expert);
    src_ptrs[5] = reinterpret_cast<const uint8_t*>(fc2_g_base + expert);
  }
  thread_local std::vector<uint8_t> scale_transpose_buf;
  bool used_staged_scales = false;
  auto staged_guard = gsl::finally([this, stream, &used_staged_scales]() noexcept {
    if (used_staged_scales) {
      RecordStagedScaleCompletion(stream);
    }
  });
  for (size_t bank = 0; bank < 6; ++bank) {
    const size_t dst_off = bank_offsets[bank] + SafeInt<size_t>(slot) * resident_bank_bytes_[bank];
    const uint8_t* copy_src = src_ptrs[bank];
    if ((int4_bank_mode_ || int2_bank_mode_) && (bank == 2 || bank == 3)) {
      if (stream) {
        uint8_t* staged = AcquireStagedScaleBuffer(resident_bank_bytes_[bank]);
        CopyOrTransposeScaleBankToHost(bank, src_ptrs[bank], staged);
        copy_src = staged;
        used_staged_scales = true;
      } else {
        if (scale_transpose_buf.size() < resident_bank_bytes_[bank]) {
          scale_transpose_buf.resize(resident_bank_bytes_[bank]);
        }
        CopyOrTransposeScaleBankToHost(bank, src_ptrs[bank], scale_transpose_buf.data());
        copy_src = scale_transpose_buf.data();
      }
    }
    if (stream) {
      CUDA_CALL_THROW(cudaMemcpyAsync(slab + dst_off, copy_src, resident_bank_bytes_[bank],
                                      cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CALL_THROW(cudaMemcpy(slab + dst_off, copy_src, resident_bank_bytes_[bank],
                                 cudaMemcpyHostToDevice));
    }
  }
  if (nvfp4_fc1_b_ && fc1_bias_slab) {
    const size_t bias_row_bytes = static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(uint16_t));
    const uint8_t* src_b =
        static_cast<const uint8_t*>(nvfp4_fc1_b_->DataRaw()) +
        static_cast<size_t>(SafeInt<size_t>(expert) * bias_row_bytes);
    uint8_t* dst_b = fc1_bias_slab + static_cast<size_t>(SafeInt<size_t>(slot) * bias_row_bytes);
    if (stream) {
      CUDA_CALL_THROW(cudaMemcpyAsync(dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CALL_THROW(cudaMemcpy(dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice));
    }
  }
  if (host_cache_bytes_ > 0) {
    if (stream) {
      CUDA_CALL_THROW(cudaStreamSynchronize(stream));
    }
    if (acquired_from_cache) {
      cache_lease.MarkDeviceReadsComplete();
      cache_lease.Release();
      if (evict_host_cache) {
        file_expert_store_.Evict(expert);
        host_slot_table_dirty_ = true;
      }
    }
  }
}

void QMoEOffload::CopyExpertToResidentSlot(int expert, int slot, cudaStream_t stream) const {
  CopyExpertToTargetSlab(resident_slab_.get(), resident_bank_offsets_,
                         resident_fc1_bias_slab_ ? resident_fc1_bias_slab_.get() : nullptr,
                         physical_slots_, expert, slot, stream, /*evict_host_cache=*/true);
}

bool QMoEOffload::HasPeerDecode() const noexcept {
  if (!nvfp4_mode_ || peer_devices_.empty() || peer_resident_slots_ <= 0) return false;
  for (const auto& prt : peer_devices_) {
    if (prt.resident_slab == nullptr || prt.d_decode_ws == nullptr || prt.d_slot_table_peer == nullptr) {
      return false;
    }
  }
  return true;
}

Status QMoEOffload::RecordPeerDecodeStep(int peer_idx, void* peer_stream, int tile_rows,
                                         const volatile int32_t* cancel_flag) {
  if (!HasPeerDecode() || tile_rows <= 0 || peer_idx < 0 ||
      static_cast<size_t>(peer_idx) >= peer_devices_.size()) {
    return Status::OK();
  }
  const auto& prt = peer_devices_[static_cast<size_t>(peer_idx)];
  const size_t pidx = static_cast<size_t>(peer_idx);
  ORT_RETURN_IF_NOT(decode_state_ && decode_state_->d_pinned_on_peer[pidx] != nullptr &&
                        decode_state_->d_peer_req_on_peer[pidx] != nullptr &&
                        decode_state_->d_peer_done_on_peer[pidx] != nullptr,
                    "QMoEOffload peer decode state is not mapped.");
  ORT_RETURN_IF_NOT(static_cast<size_t>(tile_rows) <= prt.decode_ws_cap_rows,
                    "QMoEOffload peer decode tile_rows (", tile_rows, ") exceeds allocated capacity (",
                    prt.decode_ws_cap_rows, ").");

  cudaStream_t ps = static_cast<cudaStream_t>(peer_stream);
  const int routes = SafeInt<int>(tile_rows) * static_cast<int>(k_);
  const size_t cap_routes = SafeInt<size_t>(prt.decode_ws_cap_rows) * static_cast<size_t>(k_);
  size_t ws_off = 0;
  auto* d_peer_last_seq = reinterpret_cast<uint64_t*>(prt.d_decode_ws + AddSlab(sizeof(uint64_t), ws_off));
  auto* d_peer_arrive = reinterpret_cast<unsigned int*>(prt.d_decode_ws + AddSlab(sizeof(unsigned int), ws_off));
  auto* d_peer_orig_indices = reinterpret_cast<int*>(prt.d_decode_ws + AddSlab(cap_routes * sizeof(int), ws_off));
  auto* d_peer_hit_ids = reinterpret_cast<int*>(prt.d_decode_ws + AddSlab(cap_routes * sizeof(int), ws_off));
  auto* d_peer_hit_compact = reinterpret_cast<int*>(prt.d_decode_ws + AddSlab(cap_routes * sizeof(int), ws_off));
  auto* d_peer_is_hit = reinterpret_cast<int*>(prt.d_decode_ws + AddSlab(cap_routes * sizeof(int), ws_off));
  void* d_peer_input = prt.d_decode_ws + AddSlab(prt.decode_ws_cap_rows * hidden_size_ * sizeof(uint16_t), ws_off);
  void* d_peer_inter = prt.d_decode_ws + AddSlab(cap_routes * inter_size_ * sizeof(uint16_t), ws_off);
  void* d_peer_wave_out = prt.d_decode_ws + AddSlab(cap_routes * hidden_size_ * sizeof(uint16_t), ws_off);

  const int* host_indices_mapped =
      reinterpret_cast<const int*>(decode_state_->d_pinned_on_peer[pidx] + decode_state_->last_host_index_offset);
  const void* host_input_mapped = decode_state_->d_pinned_on_peer[pidx] + decode_state_->last_host_input_offset;
  void* host_result_mapped = decode_state_->d_pinned_on_peer[pidx] + decode_state_->last_host_result_offset;
  const int input_vec4_count =
      static_cast<int>((SafeInt<size_t>(tile_rows) * hidden_size_ * sizeof(uint16_t)) / sizeof(uint4));

  CUDA_RETURN_IF_ERROR(LaunchQMoEPeerWaitAndClassify(
      host_indices_mapped, host_input_mapped, input_vec4_count,
      decode_state_->d_peer_req_on_peer[pidx], d_peer_last_seq,
      prt.d_slot_table_peer, num_experts_, routes, static_cast<int>(k_),
      d_peer_orig_indices, d_peer_hit_ids, d_peer_hit_compact, d_peer_is_hit,
      d_peer_input, ps, cancel_flag));

  const ck::ActivationParams runner_activation = BuildRunnerActivationParams(
      activation_type_, activation_alpha_, activation_beta_, swiglu_limit_, swiglu_fusion_, is_situ_);

  const uint8_t* fc1_w = prt.resident_slab + prt.bank_offsets[0];
  const uint8_t* fc2_w = prt.resident_slab + prt.bank_offsets[1];
  const uint8_t* fc1_s = prt.resident_slab + prt.bank_offsets[2];
  const uint8_t* fc2_s = prt.resident_slab + prt.bank_offsets[3];

  if (int3_bank_mode_) {
    Int3MoeParams p{};
    p.tensor_core_min_routes = int3_tc_min_routes_;
    p.input = d_peer_input;
    p.output = nullptr;
    p.activation = d_peer_inter;
    p.fc2_partial = d_peer_wave_out;
    p.experts = d_peer_hit_compact;
    p.num_experts = prt.resident_slots;
    p.fc1 = {fc1_w, fc1_s, nullptr, prt.resident_fc1_bias_slab, 3};
    p.fc2 = {fc2_w, fc2_s, nullptr, prt.fc2_bias_gpu, 3};
    p.rows = tile_rows;
    p.hidden = hidden_size_;
    p.intermediate = inter_size_;
    p.top_k = static_cast<int>(k_);
    p.block_size = int3_block_size_;
    p.alpha = activation_alpha_;
    p.beta = activation_beta_;
    p.limit = swiglu_limit_;
    p.is_bfloat16 = is_bf16_;
    p.source_route_ids = d_peer_hit_ids;
    p.fc2_bias_route_ids = nullptr;
    p.fc2_bias_expert_indices = d_peer_orig_indices;
    p.input_is_gathered = false;
    p.total_routes_override = routes;
    CUDA_RETURN_IF_ERROR(LaunchInt3Moe(p, ps, nullptr, nullptr));
  } else if (int2_bank_mode_) {
    if (is_bf16_) {
      gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint2b_t>(
          reinterpret_cast<const __nv_bfloat16*>(d_peer_input),
          reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
          reinterpret_cast<const __nv_bfloat16*>(fc1_s),
          reinterpret_cast<const __nv_bfloat16*>(prt.resident_fc1_bias_slab),
          reinterpret_cast<__nv_bfloat16*>(d_peer_inter),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, inter_size_, hidden_size_, int2_block_size_,
          prt.sm, runner_activation, d_peer_hit_ids, tile_rows, nullptr, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
          ,
          moe_tc_min_rows_
#endif
      );
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint2b_t>(
          reinterpret_cast<const __nv_bfloat16*>(d_peer_inter),
          reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
          reinterpret_cast<const __nv_bfloat16*>(fc2_s),
          nullptr,
          reinterpret_cast<__nv_bfloat16*>(d_peer_wave_out),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, hidden_size_, inter_size_, int2_block_size_,
          prt.sm, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
          ,
          moe_tc_min_rows_
#endif
      );
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else {
      gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint2b_t>(
          reinterpret_cast<const half*>(d_peer_input),
          reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
          reinterpret_cast<const half*>(fc1_s),
          reinterpret_cast<const half*>(prt.resident_fc1_bias_slab),
          reinterpret_cast<half*>(d_peer_inter),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, inter_size_, hidden_size_, int2_block_size_,
          prt.sm, runner_activation, d_peer_hit_ids, tile_rows, nullptr, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
          ,
          moe_tc_min_rows_
#endif
      );
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint2b_t>(
          reinterpret_cast<const half*>(d_peer_inter),
          reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
          reinterpret_cast<const half*>(fc2_s),
          nullptr,
          reinterpret_cast<half*>(d_peer_wave_out),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, hidden_size_, inter_size_, int2_block_size_,
          prt.sm, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
          ,
          moe_tc_min_rows_
#endif
      );
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
  } else if (int4_bank_mode_) {
    if (is_bf16_) {
      gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint4b_t>(
          reinterpret_cast<const __nv_bfloat16*>(d_peer_input),
          reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
          reinterpret_cast<const __nv_bfloat16*>(fc1_s),
          reinterpret_cast<const __nv_bfloat16*>(prt.resident_fc1_bias_slab),
          reinterpret_cast<__nv_bfloat16*>(d_peer_inter),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, inter_size_, hidden_size_, 32, prt.sm,
          runner_activation, d_peer_hit_ids, tile_rows, nullptr, ps, moe_tc_min_rows_);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint4b_t>(
          reinterpret_cast<const __nv_bfloat16*>(d_peer_inter),
          reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
          reinterpret_cast<const __nv_bfloat16*>(fc2_s),
          nullptr,
          reinterpret_cast<__nv_bfloat16*>(d_peer_wave_out),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, hidden_size_, inter_size_, 32, prt.sm, ps,
          moe_tc_min_rows_);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else {
      gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint4b_t>(
          reinterpret_cast<const half*>(d_peer_input),
          reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
          reinterpret_cast<const half*>(fc1_s),
          reinterpret_cast<const half*>(prt.resident_fc1_bias_slab),
          reinterpret_cast<half*>(d_peer_inter),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, inter_size_, hidden_size_, 32, prt.sm,
          runner_activation, d_peer_hit_ids, tile_rows, nullptr, ps, moe_tc_min_rows_);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint4b_t>(
          reinterpret_cast<const half*>(d_peer_inter),
          reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
          reinterpret_cast<const half*>(fc2_s),
          nullptr,
          reinterpret_cast<half*>(d_peer_wave_out),
          nullptr, d_peer_hit_compact, prt.resident_slots, routes, hidden_size_, inter_size_, 32, prt.sm, ps,
          moe_tc_min_rows_);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
  } else {
    ORT_RETURN_IF(relu2_mode_, "QMoEOffload MXFP4 relu2 mode does not support peer decode.");
    const float* fc1_g = reinterpret_cast<const float*>(prt.resident_slab + prt.bank_offsets[4]);
    const float* fc2_g = reinterpret_cast<const float*>(prt.resident_slab + prt.bank_offsets[5]);
    const int fp4_group = mxfp4_mode_ ? 32 : 16;
    if (is_bf16_) {
      gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<__nv_bfloat16>(
          reinterpret_cast<const __nv_bfloat16*>(d_peer_input), fc1_w,
          nullptr, fc1_s, fc1_g, reinterpret_cast<const __nv_bfloat16*>(prt.resident_fc1_bias_slab),
          reinterpret_cast<__nv_bfloat16*>(d_peer_inter), nullptr, d_peer_hit_compact, prt.resident_slots,
          routes, inter_size_, hidden_size_, fp4_group, prt.sm, runner_activation, gemv::MoeGemvConfig::kDefault,
          false, true, d_peer_hit_ids, tile_rows, ps, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_fp4_symmetric<__nv_bfloat16>(
          reinterpret_cast<const __nv_bfloat16*>(d_peer_inter), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
          reinterpret_cast<__nv_bfloat16*>(d_peer_wave_out), nullptr, d_peer_hit_compact, prt.resident_slots,
          routes, hidden_size_, inter_size_, fp4_group, prt.sm, gemv::MoeGemvConfig::kDefault,
          false, true, ps, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else {
      gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<half>(
          reinterpret_cast<const half*>(d_peer_input), fc1_w,
          nullptr, fc1_s, fc1_g, reinterpret_cast<const half*>(prt.resident_fc1_bias_slab),
          reinterpret_cast<half*>(d_peer_inter), nullptr, d_peer_hit_compact, prt.resident_slots,
          routes, inter_size_, hidden_size_, fp4_group, prt.sm, runner_activation, gemv::MoeGemvConfig::kDefault,
          false, true, d_peer_hit_ids, tile_rows, ps, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_fp4_symmetric<half>(
          reinterpret_cast<const half*>(d_peer_inter), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
          reinterpret_cast<half*>(d_peer_wave_out), nullptr, d_peer_hit_compact, prt.resident_slots,
          routes, hidden_size_, inter_size_, fp4_group, prt.sm, gemv::MoeGemvConfig::kDefault,
          false, true, ps, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
  }

  if (is_bf16_) {
    CUDA_RETURN_IF_ERROR(LaunchQMoEPeerScatterAndDone(
        reinterpret_cast<const __nv_bfloat16*>(d_peer_wave_out),
        reinterpret_cast<__nv_bfloat16*>(host_result_mapped),
        d_peer_is_hit, d_peer_last_seq, d_peer_arrive, decode_state_->d_peer_done_on_peer[pidx],
        routes, hidden_size_, tile_rows, static_cast<int>(k_), ps));
  } else {
    CUDA_RETURN_IF_ERROR(LaunchQMoEPeerScatterAndDone(
        reinterpret_cast<const half*>(d_peer_wave_out),
        reinterpret_cast<half*>(host_result_mapped),
        d_peer_is_hit, d_peer_last_seq, d_peer_arrive, decode_state_->d_peer_done_on_peer[pidx],
        routes, hidden_size_, tile_rows, static_cast<int>(k_), ps));
  }
  return Status::OK();
}

void QMoEOffload::BatchCopyExpertsToResidentSlots(
    const int* experts, const int* slots, int count, cudaStream_t stream) const {
  if (count <= 0) return;
  if (host_cache_bytes_ == 0 || !file_expert_store_.IsInitialized()) {
#if defined(_WIN32)
    MEMORY_PRIORITY_INFORMATION orig_prio{};
    const bool had_prio = (stream == nullptr) &&
                          (GetThreadInformation(GetCurrentThread(), ThreadMemoryPriority,
                                                &orig_prio, sizeof(orig_prio)) != FALSE);
    if (stream == nullptr) {
      MEMORY_PRIORITY_INFORMATION low_prio{};
      low_prio.MemoryPriority = MEMORY_PRIORITY_VERY_LOW;
      static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority,
                                             &low_prio, sizeof(low_prio)));
    }
#endif
    for (int i = 0; i < count; ++i) {
      CopyExpertToResidentSlot(experts[i], slots[i], stream);
    }
#if defined(_WIN32)
    if (stream == nullptr) {
      if (had_prio) {
        static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority,
                                               &orig_prio, sizeof(orig_prio)));
      } else {
        MEMORY_PRIORITY_INFORMATION norm_prio{};
        norm_prio.MemoryPriority = MEMORY_PRIORITY_NORMAL;
        static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority,
                                               &norm_prio, sizeof(norm_prio)));
      }
      static_cast<void>(SetProcessWorkingSetSize(
          GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1)));
    }
#endif
    return;
  }
  uint8_t* slab = resident_slab_.get();
  if (!slab) return;
  int dev_id = 0;
  static_cast<void>(cudaGetDevice(&dev_id));
  auto& dma_state = DevicePrefillDmaState::ForDevice(dev_id);
  const size_t cap_per_buf = (dma_state.host_staging[0] && dma_state.host_staging[1] && nvfp4_layout_.stride > 0)
                                 ? (dma_state.host_staging_bytes / nvfp4_layout_.stride)
                                 : 0;
  if (cap_per_buf * 2 < static_cast<size_t>(count)) {
    for (int i = 0; i < count; ++i) {
      CopyExpertToResidentSlot(experts[i], slots[i], stream);
    }
    return;
  }
  const std::array<size_t, 6> offsets{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                      nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales,
                                      nvfp4_layout_.fc1_global_scale, nvfp4_layout_.fc2_global_scale};
  std::vector<qmoe_shared::ExpertBlockLease> leases(static_cast<size_t>(count));
  // The guards drop every pin on any exit: a failed read, a CUDA error below, or normal completion.
  std::vector<qmoe_shared::ScopedExpertLease> lease_guards(static_cast<size_t>(count));
  std::vector<uint8_t> acquired(static_cast<size_t>(count), 0);
  std::vector<int> miss_indices;
  miss_indices.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    const int e = experts[i];
    auto& guard = lease_guards[static_cast<size_t>(i)];
    if (e >= 0 && e < num_experts_ && guard.TryAcquireCached(file_expert_store_, e, &leases[static_cast<size_t>(i)])) {
      acquired[static_cast<size_t>(i)] = 1;
      if (stream) guard.SetDeviceReadBarrier(&SynchronizeStreamBarrier, stream);
    } else {
      miss_indices.push_back(i);
    }
  }
  std::vector<int> miss_pos(static_cast<size_t>(count), -1);
  if (!miss_indices.empty()) {
    std::vector<uint8_t> read_ok(miss_indices.size(), 0);
    for (size_t m = 0; m < miss_indices.size(); ++m) {
      miss_pos[static_cast<size_t>(miss_indices[m])] = static_cast<int>(m);
    }
    auto read_fn = [&](ptrdiff_t m_idx) noexcept {
      const size_t m = static_cast<size_t>(m_idx);
      const int e = experts[miss_indices[m]];
      uint8_t* dst = dma_state.host_staging[m & 1] + (m >> 1) * nvfp4_layout_.stride;
      read_ok[m] = file_expert_store_.ReadExpertDirect(e, dst) ? 1 : 0;
    };
    if (miss_indices.size() > 1) {
      SharedSpinPool(cpu_threads_).ParallelFor(static_cast<ptrdiff_t>(miss_indices.size()), read_fn, 1);
    } else {
      read_fn(0);
    }
    for (size_t m = 0; m < miss_indices.size(); ++m) {
      if (!read_ok[m]) {
        ORT_THROW("Cannot read expert for resident upload: ", experts[miss_indices[m]]);
      }
    }
  }
  if (stream) {
    for (int i = 0; i < count; ++i) {
      if (acquired[static_cast<size_t>(i)]) lease_guards[static_cast<size_t>(i)].MarkDeviceReadsQueued();
    }
  }
  thread_local std::vector<uint8_t> batch_scale_transpose_buf;
  for (int i = 0; i < count; ++i) {
    const int slot = slots[i];
    if (slot < 0 || slot >= physical_slots_) continue;
    const size_t m = static_cast<size_t>(miss_pos[static_cast<size_t>(i)]);
    const uint8_t* base = acquired[static_cast<size_t>(i)]
                              ? leases[static_cast<size_t>(i)].data
                              : (dma_state.host_staging[m & 1] + (m >> 1) * nvfp4_layout_.stride);
    bool used_staged_scales = false;
    auto staged_guard = gsl::finally([this, stream, &used_staged_scales]() noexcept {
      if (used_staged_scales) {
        RecordStagedScaleCompletion(stream);
      }
    });
    for (size_t bank = 0; bank < 6; ++bank) {
      const size_t dst_off = resident_bank_offsets_[bank] + SafeInt<size_t>(slot) * resident_bank_bytes_[bank];
      const uint8_t* copy_src = base + offsets[bank];
      const bool xpose = (int4_bank_mode_ || int2_bank_mode_) && (bank == 2 || bank == 3);
      if (xpose) {
        if (stream) {
          uint8_t* staged = AcquireStagedScaleBuffer(resident_bank_bytes_[bank]);
          CopyOrTransposeScaleBankToHost(bank, copy_src, staged);
          copy_src = staged;
          used_staged_scales = true;
        } else {
          if (batch_scale_transpose_buf.size() < resident_bank_bytes_[bank]) {
            batch_scale_transpose_buf.resize(resident_bank_bytes_[bank]);
          }
          CopyOrTransposeScaleBankToHost(bank, copy_src, batch_scale_transpose_buf.data());
          copy_src = batch_scale_transpose_buf.data();
        }
      }
      if (stream) {
        CUDA_CALL_THROW(cudaMemcpyAsync(slab + dst_off, copy_src, resident_bank_bytes_[bank],
                                        cudaMemcpyHostToDevice, stream));
      } else {
        CUDA_CALL_THROW(cudaMemcpy(slab + dst_off, copy_src, resident_bank_bytes_[bank],
                                   cudaMemcpyHostToDevice));
      }
    }
    if (nvfp4_fc1_b_ && resident_fc1_bias_slab_) {
      const size_t bias_row_bytes = static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(uint16_t));
      const uint8_t* src_b =
          static_cast<const uint8_t*>(nvfp4_fc1_b_->DataRaw()) +
          static_cast<size_t>(SafeInt<size_t>(experts[i]) * bias_row_bytes);
      uint8_t* dst_b =
          resident_fc1_bias_slab_.get() + static_cast<size_t>(SafeInt<size_t>(slot) * bias_row_bytes);
      if (stream) {
        CUDA_CALL_THROW(cudaMemcpyAsync(dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice, stream));
      } else {
        CUDA_CALL_THROW(cudaMemcpy(dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice));
      }
    }
  }
  if (stream) {
    CUDA_CALL_THROW(cudaStreamSynchronize(stream));
  }
  TrimStagedScaleBuffers(2);
  for (int i = 0; i < count; ++i) {
    if (acquired[static_cast<size_t>(i)]) {
      auto& guard = lease_guards[static_cast<size_t>(i)];
      guard.MarkDeviceReadsComplete();
      guard.Release();
      file_expert_store_.Evict(experts[i]);
      host_slot_table_dirty_ = true;
    }
  }
}

void QMoEOffload::RestoreAndSeedResidentSlab(
    const int* prompt_hist, int total_prompt_routes, bool enable_seeding, cudaStream_t stream) const {
  if (!nvfp4_mode_ || resident_slots_ <= 0 || resident_slab_bytes_ == 0) return;
  if (promo_stream_) {
    static_cast<void>(cudaStreamSynchronize(promo_stream_));
  }
  if (!pending_promotions_.empty()) {
    for (const auto& p : pending_promotions_) {
      if (p.evicted_expert >= 0 && p.victim_slot >= 0) {
        expert_slot_[p.evicted_expert] = -1;
        slot_expert_[p.victim_slot] = -1;
      }
      slot_expert_[p.target_slot] = p.candidate;
      expert_slot_[p.candidate] = p.target_slot;
      if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
        if (p.holds_store_lease) {
          file_expert_store_.ReleaseLease(p.candidate);
        }
        if (host_cache_bytes_ > 0) {
          file_expert_store_.Evict(p.candidate);
          host_slot_table_dirty_ = true;
        }
      }
    }
    pending_promotions_.clear();
    slot_table_dirty_ = true;
  }

  bool vmm_grown = false;
  if (vmm_resident_slab_ && !elastic_tail_loaned_ && vmm_lent_target_slots_ > physical_slots_) {
    const int old_phys = physical_slots_;
    const int grown = vmm_resident_slab_->GrowToSlots(vmm_lent_target_slots_);
    if (grown > old_phys) {
      if (static_cast<int>(slot_expert_.size()) < grown) {
        slot_expert_.resize(grown, -1);
      }
      physical_slots_ = grown;
      resident_slots_ = std::max(0, grown - spare_slots_ - dummy_slots_);
      base_resident_slots_ = resident_slots_;
      if (!host_complement_mode_) {
        int occupied = 0;
        for (int s = 0; s < grown; ++s) {
          if (slot_expert_[s] >= 0) ++occupied;
        }
        const int fill_start = std::max(old_phys, core_resident_slots_ + spare_slots_);
        std::vector<int> exps_to_copy;
        std::vector<int> slots_to_copy;
        size_t rank_cursor = 0;
        const auto& rank_src = !ranked_experts_.empty() ? ranked_experts_ : initial_experts_;
        for (int s = fill_start; s < grown && occupied < resident_slots_; ++s) {
          if (slot_expert_[s] >= 0) continue;
          int chosen = -1;
          while (rank_cursor < rank_src.size()) {
            const int cand = rank_src[rank_cursor++];
            if (cand >= 0 && cand < num_experts_ && expert_slot_[cand] < 0 &&
                (peer_expert_slot_.empty() || peer_expert_slot_[cand] < 0)) {
              chosen = cand;
              break;
            }
          }
          if (chosen < 0) {
            for (int e = 0; e < num_experts_; ++e) {
              if (expert_slot_[e] < 0 && (peer_expert_slot_.empty() || peer_expert_slot_[e] < 0)) {
                chosen = e;
                break;
              }
            }
          }
          if (chosen < 0) break;
          exps_to_copy.push_back(chosen);
          slots_to_copy.push_back(s);
          slot_expert_[s] = chosen;
          expert_slot_[chosen] = s;
          ++occupied;
        }
        if (!exps_to_copy.empty()) {
          BatchCopyExpertsToResidentSlots(exps_to_copy.data(), slots_to_copy.data(),
                                          static_cast<int>(exps_to_copy.size()), stream);
          slot_table_dirty_ = true;
          vmm_grown = true;
        }
      }
      if (owned_layer_cache_) {
        std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
        owned_layer_cache_->resident_slots = resident_slots_;
        owned_layer_cache_->physical_slots = physical_slots_;
      }
      if (session_controller_) {
        session_controller_->BumpGraphGeneration();
      }
    }
    vmm_lent_target_slots_ = 0;
  }

  const bool was_lent = (resident_slab_ == nullptr);
  if (was_lent) {
    resident_slab_ = AllocateReservedDeviceSlab(resident_slab_bytes_);
    ORT_ENFORCE(resident_slab_ != nullptr,
                "QMoEOffload failed to restore lent resident slab of ", resident_slab_bytes_, " bytes.");
    slot_expert_.assign(physical_slots_, -1);
    expert_slot_.assign(num_experts_, -1);
    if (owned_layer_cache_) {
      std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
      owned_layer_cache_->slab_ptr = resident_slab_.get();
    }
    if (session_controller_ && resident_slab_.get() != last_slab_ptr_) {
      session_controller_->BumpGraphGeneration();
    }
    last_slab_ptr_ = resident_slab_.get();
  }

  bool modified = was_lent || vmm_grown;
  const int init_slots = std::min(resident_slots_, base_resident_slots_ > 0 ? base_resident_slots_ : resident_slots_);
  auto phys_slot_for_init = [&](int idx) noexcept -> int {
    return (vmm_resident_slab_ && idx >= core_resident_slots_) ? (idx + spare_slots_) : idx;
  };
  if (!enable_seeding) {
    if (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host) {
      if (stream) {
        CUDA_CALL_THROW(cudaStreamSynchronize(stream));
      }
      while (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host) {
        std::this_thread::yield();
      }
      decode_state_->launched_seq = *decode_state_->doorbell_done_host;
      decode_state_->last_promoted_seq = decode_state_->launched_seq;
      last_promoted_async_seq_ = async_launched_seq_;
    }
    const float init_ema = static_cast<float>(k_) / static_cast<float>(std::max(1, num_experts_));
    for (int e = 0; e < num_experts_; ++e) {
      expert_score_[e] = 0.0f;
      if (static_cast<size_t>(e) < expert_presence_ema_.size()) expert_presence_ema_[e] = 0.0f;
      if (resident_phase_scores_) decode_score_[e] = 0.0f;
    }
    for (int slot = 0; slot < init_slots; ++slot) {
      const int e = (static_cast<size_t>(slot) < initial_experts_.size()) ? initial_experts_[slot] : slot;
      if (e >= 0 && e < num_experts_) {
        const float prior =
            2.5f + 5.5f * (static_cast<float>(init_slots - slot) / static_cast<float>(std::max(1, init_slots)));
        expert_score_[e] = prior;
        if (static_cast<size_t>(e) < expert_presence_ema_.size()) expert_presence_ema_[e] = init_ema;
        if (resident_phase_scores_) decode_score_[e] = prior;
      }
    }
    routes_since_decay_ = 0;
    phase_routes_since_decay_ = {0, 0};
    resident_decode_active_ = false;
    sync_routes_pending_ = false;
    for (auto& r : last_cold_routes_) r.clear();

    if (was_lent) {
      slot_expert_.assign(std::max(physical_slots_, max_physical_slots_), -1);
      std::vector<int> restore_experts;
      std::vector<int> restore_slots;
      for (int idx = 0; idx < init_slots; ++idx) {
        const int pslot = phys_slot_for_init(idx);
        if (pslot >= physical_slots_) continue;
        const int e = (static_cast<size_t>(idx) < initial_experts_.size()) ? initial_experts_[idx] : idx;
        restore_experts.push_back(e);
        restore_slots.push_back(pslot);
        slot_expert_[pslot] = e;
        expert_slot_[e] = pslot;
      }
      if (!restore_experts.empty()) {
        BatchCopyExpertsToResidentSlots(restore_experts.data(), restore_slots.data(),
                                        static_cast<int>(restore_experts.size()), stream);
      }
    } else {
      DoorbellService::Instance().WaitForNodeIdle(this);
      if (async_work_) {
        for (auto& r : async_work_->expert_routes) r.clear();
      }
      if (static_cast<int>(slot_expert_.size()) < std::max(physical_slots_, max_physical_slots_)) {
        slot_expert_.resize(std::max(physical_slots_, max_physical_slots_), -1);
      }
      bool matches = true;
      std::vector<uint8_t> want_phys(static_cast<size_t>(physical_slots_), 0);
      for (int idx = 0; idx < init_slots; ++idx) {
        const int pslot = phys_slot_for_init(idx);
        if (pslot >= physical_slots_) continue;
        want_phys[static_cast<size_t>(pslot)] = 1;
        const int e = (static_cast<size_t>(idx) < initial_experts_.size()) ? initial_experts_[idx] : idx;
        if (slot_expert_[pslot] != e) {
          matches = false;
          break;
        }
      }
      for (int pslot = 0; pslot < physical_slots_; ++pslot) {
        if (!want_phys[static_cast<size_t>(pslot)] && slot_expert_[pslot] >= 0) {
          expert_slot_[slot_expert_[pslot]] = -1;
          slot_expert_[pslot] = -1;
          modified = true;
        }
      }
      if (!matches) {
        std::vector<int> prev_slot_expert(slot_expert_.begin(), slot_expert_.end());
        slot_expert_.assign(std::max(physical_slots_, max_physical_slots_), -1);
        expert_slot_.assign(num_experts_, -1);
        std::vector<int> restore_experts;
        std::vector<int> restore_slots;
        for (int idx = 0; idx < init_slots; ++idx) {
          const int pslot = phys_slot_for_init(idx);
          if (pslot >= physical_slots_) continue;
          const int e = (static_cast<size_t>(idx) < initial_experts_.size()) ? initial_experts_[idx] : idx;
          if (static_cast<size_t>(pslot) >= prev_slot_expert.size() || prev_slot_expert[pslot] != e) {
            restore_experts.push_back(e);
            restore_slots.push_back(pslot);
          } else if (host_cache_bytes_ > 0) {
            file_expert_store_.Evict(e);
          }
          slot_expert_[pslot] = e;
          expert_slot_[e] = pslot;
        }
        if (!restore_experts.empty()) {
          BatchCopyExpertsToResidentSlots(
              restore_experts.data(), restore_slots.data(), static_cast<int>(restore_experts.size()),
              stream ? stream : promo_stream_);
        }
        modified = true;
      }
    }
  } else {
    const bool seed_nonlent =
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_SEED_NONLENT", 0) == 1;
    if (!was_lent && !seed_nonlent) {
      if (prompt_hist != nullptr && total_prompt_routes > 0 && resident_promotions_ > 0) {
        const float avg_routes = static_cast<float>(total_prompt_routes) / static_cast<float>(num_experts_);
        const float bonus_weight =
            static_cast<float>(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_SEED_WEIGHT", 150)) / 100.0f;
        for (int e = 0; e < num_experts_; ++e) {
          const int slot = expert_slot_[e];
          const float floor_score =
              (slot >= 0 && slot < physical_slots_)
                  ? (2.5f + 5.5f * (static_cast<float>(physical_slots_ - slot) /
                                    static_cast<float>(std::max(1, physical_slots_))))
                  : 0.0f;
          expert_score_[e] = floor_score;
          if (prompt_hist[e] > 0) {
            expert_score_[e] += bonus_weight * (static_cast<float>(prompt_hist[e]) / avg_routes);
          }
          if (resident_phase_scores_) decode_score_[e] = expert_score_[e];
        }
      }
      if (!modified && !slot_table_dirty_) {
        return;
      }
    } else {
      // Apply continuous exponential decay for the prompt routes before adding the prompt bonus
      // so multi-turn workloads never inflate minimum resident scores and stall PromoteResident.
      std::vector<float> combined_scores(num_experts_);
      const auto& base_scores = (resident_phase_scores_ && !decode_score_.empty()) ? decode_score_ : expert_score_;
      for (int e = 0; e < num_experts_; ++e) combined_scores[e] = base_scores[e];
      if (prompt_hist != nullptr && total_prompt_routes > 0) {
        const float avg_routes = static_cast<float>(total_prompt_routes) / static_cast<float>(num_experts_);
        const float bonus_weight =
            static_cast<float>(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_SEED_WEIGHT", 150)) / 100.0f;
        for (int e = 0; e < num_experts_; ++e) {
          if (prompt_hist[e] > 0) {
            combined_scores[e] += bonus_weight * (static_cast<float>(prompt_hist[e]) / avg_routes);
          }
        }
      }
      const int max_seed_swaps = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_PREFILL_MAX_SEED_SWAPS", 0);
      if (was_lent || max_seed_swaps > 0) {
        std::vector<int> order;
        order.reserve(num_experts_);
        for (int e = 0; e < num_experts_; ++e) {
          if (peer_expert_slot_.empty() || peer_expert_slot_[e] < 0) {
            order.push_back(e);
          }
        }
        const int sort_cnt = std::min<int>(init_slots, static_cast<int>(order.size()));
        std::partial_sort(order.begin(), order.begin() + sort_cnt, order.end(),
                          [&](int a, int b) {
                            if (combined_scores[a] != combined_scores[b]) return combined_scores[a] > combined_scores[b];
                            return a < b;
                          });
        if (was_lent) {
          std::vector<int> restore_experts(sort_cnt);
          std::vector<int> restore_slots(sort_cnt);
          for (int slot = 0; slot < sort_cnt; ++slot) {
            const int e = order[slot];
            restore_experts[slot] = e;
            restore_slots[slot] = slot;
            slot_expert_[slot] = e;
            expert_slot_[e] = slot;
            const float floor_score = 4.0f + static_cast<float>(sort_cnt - slot) * 0.25f;
            expert_score_[e] = std::max({expert_score_[e], combined_scores[e], floor_score});
            if (resident_phase_scores_) decode_score_[e] = expert_score_[e];
          }
          if (sort_cnt > 0) {
            BatchCopyExpertsToResidentSlots(restore_experts.data(), restore_slots.data(), sort_cnt, stream);
          }
        } else {
          const float margin_scale = static_cast<float>(resident_margin_percent_) / 100.0f;
          int swaps = 0;
          for (int idx = 0; idx < sort_cnt && swaps < max_seed_swaps; ++idx) {
            const int cand = order[idx];
            if (expert_slot_[cand] >= 0 || (!peer_expert_slot_.empty() && peer_expert_slot_[cand] >= 0)) continue;
            int victim_slot = -1;
            float lowest = std::numeric_limits<float>::infinity();
            for (int s = 0; s < resident_slots_ + spare_slots_; ++s) {
              const int cur_e = slot_expert_[s];
              if (cur_e >= 0 && combined_scores[cur_e] < lowest) {
                lowest = combined_scores[cur_e];
                victim_slot = s;
              }
            }
            if (victim_slot < 0 || combined_scores[cand] < lowest * margin_scale + 2.0f) break;
            const int evicted = slot_expert_[victim_slot];
            expert_slot_[evicted] = -1;
            CopyExpertToResidentSlot(cand, victim_slot, stream);
            slot_expert_[victim_slot] = cand;
            expert_slot_[cand] = victim_slot;
            ++swaps;
            ++resident_promoted_;
            modified = true;
          }
        }
      }
    }
  }

  if (modified || slot_table_dirty_) {
    if (host_cache_bytes_ > 0 && modified) {
      if (stream) {
        CUDA_CALL_THROW(cudaStreamSynchronize(stream));
      }
      file_expert_store_.WaitPrefetchIdle();
      for (int e = 0; e < num_experts_; ++e) {
        if (expert_slot_[e] >= 0) {
          file_expert_store_.Evict(e);
        }
      }
      file_expert_store_.SnapshotExpertToSlot(file_store_expert_slot_.data(), num_experts_);
      if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_HOST_CACHE_PREWARM", 1) == 1) {
        const size_t target_warm = file_expert_store_.CacheSlots();
        size_t already_warm = 0;
        for (int e = 0; e < num_experts_; ++e) {
          if (expert_slot_[e] < 0 && file_store_expert_slot_[e] >= 0) {
            ++already_warm;
          }
        }
        std::vector<int32_t> cold_to_warm;
        if (already_warm < target_warm) {
          const size_t need_warm = target_warm - already_warm;
          cold_to_warm.reserve(need_warm);
          if (!ranked_experts_.empty()) {
            for (int e : ranked_experts_) {
              if (cold_to_warm.size() >= need_warm) break;
              if (expert_slot_[e] < 0 && file_store_expert_slot_[e] < 0) {
                cold_to_warm.push_back(static_cast<int32_t>(e));
              }
            }
          } else {
            for (int e = 0; e < num_experts_ && cold_to_warm.size() < need_warm; ++e) {
              if (expert_slot_[e] < 0 && file_store_expert_slot_[e] < 0) {
                cold_to_warm.push_back(static_cast<int32_t>(e));
              }
            }
          }
        }
        if (!cold_to_warm.empty()) {
          auto warm_fn = [this, &cold_to_warm](ptrdiff_t idx) {
            qmoe_shared::ExpertBlockLease lease{};
            const int32_t e = cold_to_warm[static_cast<size_t>(idx)];
            if (file_expert_store_.AcquireReady(e, &lease)) {
              file_expert_store_.ReleaseLease(e);
            }
          };
          SharedSpinPool(cpu_threads_).ParallelFor(static_cast<ptrdiff_t>(cold_to_warm.size()), warm_fn, 1);
          file_expert_store_.SnapshotExpertToSlot(file_store_expert_slot_.data(), num_experts_);
        }
      }
      int* dst_host_table = CurrentSlotTableDev() + num_experts_;
      if (stream) {
        CUDA_CALL_THROW(cudaMemcpyAsync(dst_host_table, file_store_expert_slot_.data(),
                                        SafeInt<size_t>(num_experts_) * sizeof(int),
                                        cudaMemcpyHostToDevice, stream));
      } else {
        CUDA_CALL_THROW(cudaMemcpy(dst_host_table, file_store_expert_slot_.data(),
                                   SafeInt<size_t>(num_experts_) * sizeof(int),
                                   cudaMemcpyHostToDevice));
      }
      host_slot_table_dirty_ = false;
    }
    ++placement_epoch_;
    int* dst_table = CurrentSlotTableDev();
    if (owned_layer_cache_) {
      std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
      owned_layer_cache_->slot_table_dev_ptr = dst_table;
    }
    const int* src_table = expert_slot_.data();
    if (decode_state_ && decode_state_->pinned_slot_table) {
      std::memcpy(decode_state_->pinned_slot_table, expert_slot_.data(),
                  SafeInt<size_t>(num_experts_) * sizeof(int));
      src_table = decode_state_->pinned_slot_table;
    }
    if (stream) {
      CUDA_CALL_THROW(cudaMemcpyAsync(dst_table, src_table,
                                      SafeInt<size_t>(num_experts_) * sizeof(int),
                                      cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CALL_THROW(cudaMemcpy(dst_table, src_table,
                                 SafeInt<size_t>(num_experts_) * sizeof(int),
                                 cudaMemcpyHostToDevice));
    }
    slot_table_dirty_ = false;
  }
}

std::vector<QMoEOffload::StagedRouteObservation> QMoEOffload::TakeStagedRouteBuffer() const {
  std::lock_guard<std::mutex> lock(staged_route_spare_mutex_);
  return std::exchange(staged_route_spare_, {});
}

void QMoEOffload::ReturnStagedRouteBuffer(std::vector<StagedRouteObservation>&& buffer) const {
  buffer.clear();
  std::lock_guard<std::mutex> lock(staged_route_spare_mutex_);
  if (buffer.capacity() > staged_route_spare_.capacity()) staged_route_spare_ = std::move(buffer);
}

void QMoEOffload::RecordResidentRoute(int phase, int expert, bool hit, float weight) const {
  ++resident_total_routes_;
  ++phase_total_routes_[phase];
  if (hit) {
    ++resident_hit_routes_;
    ++phase_hit_routes_[phase];
  }
  resident_decode_active_ = phase != 0;
  auto& scores = resident_phase_scores_ && resident_decode_active_ ? decode_score_ : expert_score_;
  scores[expert] += weight;
  if (resident_phase_scores_ && !continuous_decay_) {
    auto& routes = phase_routes_since_decay_[resident_decode_active_ ? 1 : 0];
    if (++routes >= resident_decay_routes_) {
      for (auto& score : scores) score *= 0.5f;
      routes = 0;
    }
  }
}

void QMoEOffload::CommitInvocationObservation(const std::array<int, 5>& phase_rows,
                                              const std::array<std::vector<int>, 5>& phase_expert_rows,
                                              const uint8_t* invocation_expert_rows) const {
  if (!continuous_decay_ || resident_slots_ == 0) return;
  // Continuous exponential decay per committed logical invocation (v3 Section 8.2 / F7):
  // d = exp2(-delta_routes / resident_decay_routes_).
  int total_delta_routes = 0;
  int decode_delta_routes = 0;
  for (int p = 0; p < 5; ++p) {
    const int r = phase_rows[p] * static_cast<int>(k_);
    total_delta_routes += r;
    if (p != 0) decode_delta_routes += r;
  }
  const int prefill_delta_routes = total_delta_routes - decode_delta_routes;
  if (total_delta_routes > 0) {
    const int prefill_half_life = std::max(resident_decay_routes_, 32768);
    const float exp_arg =
        -(static_cast<float>(prefill_delta_routes) / static_cast<float>(prefill_half_life)) -
        (static_cast<float>(decode_delta_routes) / static_cast<float>(resident_decay_routes_));
    const float d = std::exp2(exp_arg);
    for (auto& s : expert_score_) s *= d;
  }
  if (resident_phase_scores_ && decode_delta_routes > 0) {
    const float d = std::exp2(-static_cast<float>(decode_delta_routes) / static_cast<float>(resident_decay_routes_));
    for (auto& s : decode_score_) s *= d;
  }
  // Update invocation-presence EMA (half-life = 32 invocations) from either fast invocation_expert_rows or phase_expert_rows.
  if (static_cast<int>(expert_presence_ema_.size()) == num_experts_ && total_delta_routes > 0) {
    const float d_inv = std::exp2(-1.0f / 32.0f);
    if (invocation_expert_rows != nullptr) {
      for (int e = 0; e < num_experts_; ++e) {
        const bool present = invocation_expert_rows[e] > 0;
        expert_presence_ema_[e] = d_inv * expert_presence_ema_[e] + (present ? (1.0f - d_inv) : 0.0f);
      }
    } else if (!phase_expert_rows[0].empty()) {
      for (int e = 0; e < num_experts_; ++e) {
        bool present = false;
        for (int p = 0; p < 5; ++p) {
          if (static_cast<int>(phase_expert_rows[p].size()) == num_experts_ && phase_expert_rows[p][e] > 0) {
            present = true;
            break;
          }
        }
        expert_presence_ema_[e] = d_inv * expert_presence_ema_[e] + (present ? (1.0f - d_inv) : 0.0f);
      }
    }
  }
}

Status QMoEOffload::PromoteResident(cudaStream_t stream, const InlinedVector<InlinedVector<int>>& cold_routes,
                                    int max_promotions, const int* streamed_experts, int streamed_count,
                                    bool allow_stream_reuse) const {
  const int promotion_limit =
      max_promotions > 0 ? max_promotions : (max_promotions < 0 ? 0 : resident_promotions_);
  if (pending_promotions_.empty() && promotion_limit <= 0) return Status::OK();
  constexpr float kMinScore = 1.5f;
  constexpr float kMargin = 0.75f;
  const auto& scores = resident_phase_scores_ && resident_decode_active_ ? decode_score_ : expert_score_;
  const bool use_bg_promo =
      async_ && spare_slots_ > 0 && max_promotions == 0 && streamed_experts == nullptr && bg_promo_stream_;

  // Step 1: Poll and publish any completed background promotions (v3 Section 7.5 / F3).
  if (!pending_promotions_.empty()) {
    bool sync_for_store_lease = false;
    if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
      for (const auto& p : pending_promotions_) {
        if (p.holds_store_lease) {
          sync_for_store_lease =
              (file_expert_store_.CacheSlots() <= pending_promotions_.size() + static_cast<size_t>(k_));
          break;
        }
      }
    }
    if (use_bg_promo && promo_ready_ != nullptr) {
      if (!sync_for_store_lease && num_experts_ >= 64) {
        const cudaError_t q_err = cudaEventQuery(promo_ready_);
        if (q_err == cudaErrorNotReady) {
          return Status::OK();
        }
        CUDA_RETURN_IF_ERROR(q_err);
      } else {
        CUDA_RETURN_IF_ERROR(cudaEventSynchronize(promo_ready_));
      }
    } else if (promo_stream_ != nullptr) {
      CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(promo_stream_));
    }
    InlinedVector<int32_t> evicted_to_prefetch;
    for (const auto& p : pending_promotions_) {
      if (host_complement_mode_) {
        if (p.evicted_expert >= 0 && p.host_evict_slot >= 0) {
          expert_host_slot_[p.evicted_expert] = p.host_evict_slot;
          host_slot_expert_[p.host_evict_slot] = p.evicted_expert;
          ++complement_eviction_writebacks_;
        }
        if (p.host_cand_slot >= 0) {
          expert_host_slot_[p.candidate] = -1;
          host_slot_expert_[p.host_cand_slot] = -1;
        }
      }
      if (p.evicted_expert >= 0 && p.victim_slot >= 0) {
        expert_slot_[p.evicted_expert] = -1;
        slot_expert_[p.victim_slot] = -1;
      }
      slot_expert_[p.target_slot] = p.candidate;
      expert_slot_[p.candidate] = p.target_slot;
      if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
        if (p.holds_store_lease) {
          file_expert_store_.ReleaseLease(p.candidate);
        }
        if (host_cache_bytes_ > 0) {
          host_slot_table_dirty_ = true;
          if (!SwapHostCandidateForVictim(p.candidate, p.evicted_expert, p.victim_slot,
                                          promo_stream_ ? promo_stream_ : stream)) {
            file_expert_store_.Evict(p.candidate);
            if (p.evicted_expert >= 0) {
              evicted_to_prefetch.push_back(static_cast<int32_t>(p.evicted_expert));
            }
          }
        }
      }
      ++placement_epoch_;
      ++resident_promoted_;
    }
    if (!evicted_to_prefetch.empty()) {
      file_expert_store_.Prefetch(evicted_to_prefetch.data(), evicted_to_prefetch.size(), ++ssd_prefetch_gen_);
    }
    pending_promotions_.clear();
    slot_table_dirty_ = true;
    if (use_bg_promo) {
      // Allow at least one full invocation on the new slot_table_dev_ before reusing retired victim slots (v3 Section 7.5 / F3).
      return Status::OK();
    }
  }

  if (promotion_limit <= 0) return Status::OK();

  // Count currently active logical residents.
  int active_residents = 0;
  for (int idx = 0; idx < resident_slots_ + spare_slots_; ++idx) {
    if (slot_expert_[idx] >= 0) ++active_residents;
  }

  auto effective_score = [&](int e) noexcept -> float {
    float s = scores[e];
    if (static_cast<size_t>(e) < expert_presence_ema_.size()) {
      s += presence_ema_weight_ * expert_presence_ema_[e];
    }
    return s;
  };
  size_t single_expert_bytes = 0;
  for (size_t b : resident_bank_bytes_) {
    single_expert_bytes += (b + 255u) & ~size_t{255u};
  }

  if (use_bg_promo) {
    for (int promoted = 0; promoted < std::min(promotion_limit, spare_slots_); ++promoted) {
      if (promoted >= 1 && step_promo_budget_ > 0) break;
      int candidate = -1;
      float best = kMinScore - 1.0f;
      for (int expert = 0; expert < num_experts_; ++expert) {
        if (cold_routes[expert].empty() || expert_slot_[expert] >= 0 ||
            (!peer_expert_slot_.empty() && peer_expert_slot_[expert] >= 0)) {
          continue;
        }
        bool already_pending = false;
        for (const auto& p : pending_promotions_) {
          if (p.candidate == expert) {
            already_pending = true;
            break;
          }
        }
        const float cand_score = effective_score(expert);
        if (!already_pending && cand_score > best) {
          candidate = expert;
          best = cand_score;
        }
      }
      if (candidate < 0) break;

      const int min_evict_slot = (host_cache_bytes_ == 0 && !host_complement_mode_)
                                     ? ((resident_slots_ > base_resident_slots_)
                                            ? base_resident_slots_
                                            : (resident_slots_ >= 16 ? ((resident_slots_ * 3) / 4) : 0))
                                     : 0;
      int target_slot = -1;
      for (int idx = min_evict_slot; idx < resident_slots_ + spare_slots_; ++idx) {
        if (slot_expert_[idx] < 0) {
          bool used = false;
          for (const auto& p : pending_promotions_) {
            if (p.target_slot == idx) {
              used = true;
              break;
            }
          }
          if (!used) {
            target_slot = idx;
            break;
          }
        }
      }
      if (target_slot < 0) break;

      int victim_slot = -1;
      int evicted = -1;
      if (active_residents + static_cast<int>(pending_promotions_.size()) >= resident_slots_) {
        float lowest = std::numeric_limits<float>::infinity();
        for (int idx = min_evict_slot; idx < resident_slots_ + spare_slots_; ++idx) {
          if (slot_expert_[idx] >= 0) {
            bool used = false;
            for (const auto& p : pending_promotions_) {
              if (p.victim_slot == idx) {
                used = true;
                break;
              }
            }
            const float res_score = effective_score(slot_expert_[idx]);
            if (!used && res_score < lowest) {
              lowest = res_score;
              victim_slot = idx;
            }
          }
        }
        if (victim_slot < 0) break;
        const float eff_lowest = (min_evict_slot > 0) ? std::max(lowest, 1.5f) : lowest;
        const float threshold = eff_lowest * (static_cast<float>(resident_margin_percent_) / 100.0f) + kMargin;
        if (best < threshold) break;
        evicted = slot_expert_[victim_slot];
      } else if (min_evict_slot > 0) {
        const float threshold = 1.5f * (static_cast<float>(resident_margin_percent_) / 100.0f) + kMargin;
        if (best < threshold) break;
      }

      const uint64_t route_epoch =
          resident_total_routes_ / static_cast<uint64_t>(std::max<int64_t>(1, k_));
      const uint64_t doorbell_seq =
          (decode_state_ && decode_state_->last_serviced_seq > 0) ? decode_state_->last_serviced_seq : 0;
      const uint64_t step_seq =
          session_controller_ ? session_controller_->CurrentRunId()
                              : std::max({doorbell_seq, async_launched_seq_, route_epoch});
      const bool use_ssd = !host_complement_mode_ && file_expert_store_.IsInitialized();
      const bool source_is_pinned =
          (all_expert_banks_registered_ || host_complement_mode_) && !use_ssd;
      uint8_t* pinned_bounce_slot = nullptr;
      if (!promo_budget_retained_) {
        SessionPromotionBudget::Instance().Retain(session_controller_.get());
        promo_budget_retained_ = true;
      }
      if (!SessionPromotionBudget::Instance().TryAcquire(
              session_controller_.get(), step_seq, step_promo_budget_, step_promo_bytes_, single_expert_bytes,
              !source_is_pinned, &pinned_bounce_slot,
              session_controller_ ? session_controller_->PinnedBudget() : nullptr)) {
        break;
      }
      // Once a copy reading the bounce buffer is queued, every exit path (including a later copy failing) must fence
      // it. The fence either records an event the next reuse waits on, or quarantines the buffer.
      bool bounce_reads_queued = false;
      auto bounce_fence = gsl::finally([this, &bounce_reads_queued]() noexcept {
        if (bounce_reads_queued) {
          SessionPromotionBudget::Instance().RecordBounceCopy(session_controller_.get(), promo_stream_);
        }
      });

      if (!promo_stream_) {
        int least_prio = 0, greatest_prio = 0;
        if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
          CUDA_RETURN_IF_ERROR(cudaStreamCreateWithPriority(&promo_stream_, cudaStreamNonBlocking, least_prio));
        } else {
          CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&promo_stream_, cudaStreamNonBlocking));
        }
      }
      if (!promo_ready_) {
        CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&promo_ready_, cudaEventDisableTiming));
      }
      if (slot_reader_done_recorded_ && slot_reader_done_ != nullptr) {
        CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(promo_stream_, slot_reader_done_, 0));
      }

      uint8_t* slab = resident_slab_.get();
      int host_evict_slot = -1;
      int host_cand_slot = -1;
      if (host_complement_mode_) {
        host_cand_slot = expert_host_slot_[candidate];
        if (host_cand_slot < 0) break;
        if (evicted >= 0 && victim_slot >= 0) {
          for (int h = 0; h < complement_slots_; ++h) {
            if (host_slot_expert_[h] < 0) {
              bool used = false;
              for (const auto& p : pending_promotions_) {
                if (p.host_evict_slot == h) {
                  used = true;
                  break;
                }
              }
              if (!used) {
                host_evict_slot = h;
                break;
              }
            }
          }
          if (host_evict_slot < 0) break;
          uint8_t* evict_dst = complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(host_evict_slot) * complement_stride_);
          if (nvfp4_mode_) {
            const std::array<size_t, 6> dst_offs{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                                 nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales,
                                                 nvfp4_layout_.fc1_global_scale, nvfp4_layout_.fc2_global_scale};
            for (size_t bank = 0; bank < 6; ++bank) {
              const size_t src_off = resident_bank_offsets_[bank] + static_cast<size_t>(SafeInt<size_t>(victim_slot) * resident_bank_bytes_[bank]);
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(evict_dst + dst_offs[bank], slab + src_off,
                                                   resident_bank_bytes_[bank], cudaMemcpyDeviceToHost, promo_stream_));
            }
          } else {
            const std::array<size_t, 5> dst_offs{shared_layout_.fc1_weights, shared_layout_.fc2_weights,
                                                 shared_layout_.fc1_scales, shared_layout_.fc2_scales, shared_layout_.fc1_bias};
            for (size_t bank = 0; bank < 5; ++bank) {
              const size_t src_off = resident_bank_offsets_[bank] + static_cast<size_t>(SafeInt<size_t>(victim_slot) * resident_bank_bytes_[bank]);
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(evict_dst + dst_offs[bank], slab + src_off,
                                                   resident_bank_bytes_[bank], cudaMemcpyDeviceToHost, promo_stream_));
            }
          }
        }
      }
      qmoe_shared::ExpertBlockLease ssd_lease{};
      qmoe_shared::ScopedExpertLease ssd_lease_guard;
      const uint8_t* ssd_promo_blk = nullptr;
      if (use_ssd) {
        if (!ssd_lease_guard.AcquireReady(file_expert_store_, candidate, &ssd_lease)) {
          break;
        }
        ssd_lease_guard.SetDeviceReadBarrier(&SynchronizeStreamBarrier, promo_stream_);
        ssd_promo_blk = ssd_lease.data;
      }
      if (nvfp4_mode_) {
        const uint8_t* host_sources[6]{};
        if (host_complement_mode_ || use_ssd || expert_blocks_) {
          const uint8_t* blk = host_complement_mode_
                                   ? (complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(host_cand_slot) * complement_stride_))
                                   : (use_ssd ? ssd_promo_blk
                                              : (expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(candidate) * nvfp4_layout_.stride)));
          host_sources[0] = blk + nvfp4_layout_.fc1_weights;
          host_sources[1] = blk + nvfp4_layout_.fc2_weights;
          host_sources[2] = blk + nvfp4_layout_.fc1_scales;
          host_sources[3] = blk + nvfp4_layout_.fc2_scales;
          host_sources[4] = blk + nvfp4_layout_.fc1_global_scale;
          host_sources[5] = blk + nvfp4_layout_.fc2_global_scale;
        } else {
          const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
          const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
          host_sources[0] = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[0]);
          host_sources[1] = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[1]);
          host_sources[2] = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[2]);
          host_sources[3] = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[3]);
          host_sources[4] = reinterpret_cast<const uint8_t*>(fc1_g_base + candidate);
          host_sources[5] = reinterpret_cast<const uint8_t*>(fc2_g_base + candidate);
        }
        if (pinned_bounce_slot != nullptr) {
          std::array<size_t, 6> bounce_offs{};
          size_t bounce_off = 0;
          for (size_t bank = 0; bank < 6; ++bank) {
            bounce_offs[bank] = bounce_off;
            bounce_off += (resident_bank_bytes_[bank] + 255u) & ~size_t{255u};
          }
          constexpr size_t kChunkBytes = 64u << 10;
          const bool xpose_scales = int4_bank_mode_ || int2_bank_mode_;
          const size_t copy_banks = xpose_scales ? 2 : 4;
          std::array<size_t, 5> bank_chunk_prefix{};
          for (size_t b = 0; b < copy_banks; ++b) {
            const size_t chunks = (resident_bank_bytes_[b] + kChunkBytes - 1) / kChunkBytes;
            bank_chunk_prefix[b + 1] = bank_chunk_prefix[b] + chunks;
          }
          const ptrdiff_t weight_chunks = static_cast<ptrdiff_t>(bank_chunk_prefix[copy_banks]);
          const ptrdiff_t xpose_tasks = xpose_scales ? 2 : 0;
          auto copy_chunk = [&](ptrdiff_t c_idx) noexcept {
            if (c_idx >= weight_chunks) {
              const size_t sb = static_cast<size_t>(2 + (c_idx - weight_chunks));
              CopyOrTransposeScaleBankToHost(sb, host_sources[sb], pinned_bounce_slot + bounce_offs[sb]);
              return;
            }
            const size_t u_idx = static_cast<size_t>(c_idx);
            size_t b = 0;
            while (b + 1 < copy_banks && u_idx >= bank_chunk_prefix[b + 1]) ++b;
            const size_t local_c = u_idx - bank_chunk_prefix[b];
            const size_t byte_off = local_c * kChunkBytes;
            const size_t copy_len = std::min(kChunkBytes, resident_bank_bytes_[b] - byte_off);
            std::memcpy(pinned_bounce_slot + bounce_offs[b] + byte_off,
                        host_sources[b] + byte_off, copy_len);
          };
          SharedSpinPool(cpu_threads_).ParallelFor(weight_chunks + xpose_tasks, copy_chunk, 1);
          for (size_t bank = 4; bank < 6; ++bank) {
            std::memcpy(pinned_bounce_slot + bounce_offs[bank], host_sources[bank], resident_bank_bytes_[bank]);
          }
          for (size_t bank = 0; bank < 6; ++bank) {
            host_sources[bank] = pinned_bounce_slot + bounce_offs[bank];
          }
          ssd_lease_guard.Release();
        }
        ssd_lease_guard.MarkDeviceReadsQueued();
        bool used_staged_scales = false;
        auto staged_guard = gsl::finally([this, &used_staged_scales]() noexcept {
          if (used_staged_scales) {
            RecordStagedScaleCompletion(promo_stream_);
          }
        });
        bounce_reads_queued = pinned_bounce_slot != nullptr;
        const size_t active_banks = (int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) ? 4 : 6;
        for (size_t bank = 0; bank < active_banks; ++bank) {
          const size_t slot_offset = resident_bank_offsets_[bank] + static_cast<size_t>(SafeInt<size_t>(target_slot) * resident_bank_bytes_[bank]);
          const uint8_t* copy_src = host_sources[bank];
          const bool need_sync_xpose = (int4_bank_mode_ || int2_bank_mode_) && pinned_bounce_slot == nullptr && (bank == 2 || bank == 3);
          if (need_sync_xpose) {
            uint8_t* staged = AcquireStagedScaleBuffer(resident_bank_bytes_[bank]);
            CopyOrTransposeScaleBankToHost(bank, copy_src, staged);
            copy_src = staged;
            used_staged_scales = true;
          }
          CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(slab + slot_offset, copy_src, resident_bank_bytes_[bank],
                                               cudaMemcpyHostToDevice, promo_stream_));
        }
        if (nvfp4_fc1_b_ && resident_fc1_bias_slab_) {
          const size_t bias_row_bytes = static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(uint16_t));
          const uint8_t* src_b =
              static_cast<const uint8_t*>(nvfp4_fc1_b_->DataRaw()) +
              static_cast<size_t>(SafeInt<size_t>(candidate) * bias_row_bytes);
          uint8_t* dst_b =
              resident_fc1_bias_slab_.get() + static_cast<size_t>(SafeInt<size_t>(target_slot) * bias_row_bytes);
          CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice, promo_stream_));
        }
      } else {
        const uint8_t* block = host_complement_mode_
                                   ? (complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(host_cand_slot) * complement_stride_))
                                   : (use_ssd ? ssd_promo_blk
                                              : (expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(candidate) * shared_layout_.stride)));
        const std::array<size_t, 5> sources{shared_layout_.fc1_weights, shared_layout_.fc2_weights,
                                            shared_layout_.fc1_scales, shared_layout_.fc2_scales, shared_layout_.fc1_bias};
        if (pinned_bounce_slot != nullptr) {
          std::array<size_t, 5> bounce_offs{};
          size_t bounce_off = 0;
          for (size_t bank = 0; bank < sources.size(); ++bank) {
            bounce_offs[bank] = bounce_off;
            std::memcpy(pinned_bounce_slot + bounce_off, block + sources[bank], resident_bank_bytes_[bank]);
            bounce_off += (resident_bank_bytes_[bank] + 255u) & ~size_t{255u};
          }
          if (ssd_lease_guard.held()) {
            ssd_lease_guard.Release();
          }
          bounce_reads_queued = true;
          for (size_t bank = 0; bank < sources.size(); ++bank) {
            const size_t slot_offset = resident_bank_offsets_[bank] + SafeInt<size_t>(target_slot) * resident_bank_bytes_[bank];
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(slab + slot_offset, pinned_bounce_slot + bounce_offs[bank],
                                                 resident_bank_bytes_[bank], cudaMemcpyHostToDevice, promo_stream_));
          }
        } else {
          ssd_lease_guard.MarkDeviceReadsQueued();
          for (size_t bank = 0; bank < sources.size(); ++bank) {
            const size_t slot_offset = resident_bank_offsets_[bank] + SafeInt<size_t>(target_slot) * resident_bank_bytes_[bank];
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(slab + slot_offset, block + sources[bank], resident_bank_bytes_[bank],
                                                 cudaMemcpyHostToDevice, promo_stream_));
          }
        }
      }
      if (ssd_lease_guard.held()) {
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(promo_stream_));
        ssd_lease_guard.MarkDeviceReadsComplete();
        ssd_lease_guard.Release();
      }
      pending_promotions_.push_back({candidate, target_slot, victim_slot, evicted, host_evict_slot, host_cand_slot, false});
    }
    if (!pending_promotions_.empty()) {
      CUDA_RETURN_IF_ERROR(cudaEventRecord(promo_ready_, promo_stream_));
      static_cast<void>(cudaStreamQuery(promo_stream_));
    }
    return Status::OK();
  }

  for (int promoted = 0; promoted < promotion_limit; ++promoted) {
    int candidate = -1;
    float best = kMinScore - 1.0f;
    for (int expert = 0; expert < num_experts_; ++expert) {
      if (!cold_routes[expert].empty() && expert_slot_[expert] < 0 &&
          (peer_expert_slot_.empty() || peer_expert_slot_[expert] < 0) && scores[expert] > best) {
        candidate = expert;
        best = scores[expert];
      }
    }
    if (candidate < 0) break;

    const int min_evict_slot = (host_cache_bytes_ == 0 && !host_complement_mode_)
                                   ? ((resident_slots_ > base_resident_slots_)
                                          ? base_resident_slots_
                                          : (resident_slots_ >= 16 ? ((resident_slots_ * 3) / 4) : 0))
                                   : 0;
    int target_slot = -1;
    int evicted = -1;
    int intact_victim_slot = -1;
    if (active_residents < resident_slots_) {
      if (min_evict_slot > 0) {
        const float threshold = 1.5f * (static_cast<float>(resident_margin_percent_) / 100.0f) + kMargin;
        if (best < threshold) break;
      }
      for (int idx = min_evict_slot; idx < resident_slots_ + spare_slots_; ++idx) {
        if (slot_expert_[idx] < 0) {
          target_slot = idx;
          break;
        }
      }
    } else {
      // Cache is at logical capacity C: find lowest-scoring resident victim, and if a spare physical slot
      // exists (P = C + S + D), write into the free spare physical slot first and unmap the victim!
      int victim_slot = -1;
      float lowest = std::numeric_limits<float>::infinity();
      for (int idx = min_evict_slot; idx < resident_slots_ + spare_slots_; ++idx) {
        if (slot_expert_[idx] >= 0 && scores[slot_expert_[idx]] < lowest) {
          lowest = scores[slot_expert_[idx]];
          victim_slot = idx;
        }
      }
      if (victim_slot < 0) break;
      const float eff_lowest = (min_evict_slot > 0) ? std::max(lowest, 1.5f) : lowest;
      const float threshold = eff_lowest * (static_cast<float>(resident_margin_percent_) / 100.0f) + kMargin;
      if (best < threshold) break;
      evicted = slot_expert_[victim_slot];
      for (int idx = min_evict_slot; idx < resident_slots_ + spare_slots_; ++idx) {
        if (slot_expert_[idx] < 0) {
          target_slot = idx;
          break;
        }
      }
      if (target_slot < 0) {
        target_slot = victim_slot;
      } else {
        slot_expert_[victim_slot] = -1;
        intact_victim_slot = victim_slot;
      }
    }

    const auto landing = stream_promotion_reuse_ && allow_stream_reuse
                             ? qmoe::FindLiveStreamExpert(candidate, streamed_experts, streamed_count, stream_wave_)
                             : qmoe::StreamExpertLocation{};
    const bool reuse = landing.buffer >= 0 && stream_shared_ != nullptr && stream_shared_->landing != nullptr;
    if (reuse && stream_shared_->landing_ready[landing.buffer] != nullptr) {
      CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, stream_shared_->landing_ready[landing.buffer], 0));
    }

    uint8_t* slab = resident_slab_.get();
    int host_evict_slot = -1;
    int host_cand_slot = -1;
    if (host_complement_mode_) {
      host_cand_slot = expert_host_slot_[candidate];
      if (host_cand_slot < 0) break;
      if (evicted >= 0) {
        const int evict_gpu_slot = expert_slot_[evicted];
        for (int h = 0; h < complement_slots_; ++h) {
          if (host_slot_expert_[h] < 0) {
            host_evict_slot = h;
            break;
          }
        }
        if (host_evict_slot < 0) break;
        uint8_t* evict_dst = complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(host_evict_slot) * complement_stride_);
        if (nvfp4_mode_) {
          const std::array<size_t, 6> dst_offs{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                               nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales,
                                               nvfp4_layout_.fc1_global_scale, nvfp4_layout_.fc2_global_scale};
          for (size_t bank = 0; bank < 6; ++bank) {
            const size_t src_off = resident_bank_offsets_[bank] + static_cast<size_t>(SafeInt<size_t>(evict_gpu_slot) * resident_bank_bytes_[bank]);
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(evict_dst + dst_offs[bank], slab + src_off,
                                                 resident_bank_bytes_[bank], cudaMemcpyDeviceToHost, stream));
          }
        } else {
          const std::array<size_t, 5> dst_offs{shared_layout_.fc1_weights, shared_layout_.fc2_weights,
                                               shared_layout_.fc1_scales, shared_layout_.fc2_scales, shared_layout_.fc1_bias};
          for (size_t bank = 0; bank < 5; ++bank) {
            const size_t src_off = resident_bank_offsets_[bank] + static_cast<size_t>(SafeInt<size_t>(evict_gpu_slot) * resident_bank_bytes_[bank]);
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(evict_dst + dst_offs[bank], slab + src_off,
                                                 resident_bank_bytes_[bank], cudaMemcpyDeviceToHost, stream));
          }
        }
      }
    }
    qmoe_shared::ExpertBlockLease ssd_lease{};
    qmoe_shared::ScopedExpertLease ssd_lease_guard;
    const bool use_ssd = !host_complement_mode_ && !reuse && file_expert_store_.IsInitialized();
    if (use_ssd) {
      if (!ssd_lease_guard.AcquireReady(file_expert_store_, candidate, &ssd_lease)) {
        if (intact_victim_slot >= 0 && evicted >= 0) {
          slot_expert_[intact_victim_slot] = evicted;
        }
        break;
      }
      ssd_lease_guard.SetDeviceReadBarrier(&SynchronizeStreamBarrier, stream);
      ssd_lease_guard.MarkDeviceReadsQueued();
    }
    if (nvfp4_mode_) {
      const uint8_t* host_sources[6]{};
      if (host_complement_mode_ || use_ssd || expert_blocks_) {
        const uint8_t* blk = host_complement_mode_
                                 ? (complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(host_cand_slot) * complement_stride_))
                                 : (use_ssd ? ssd_lease.data
                                            : (expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(candidate) * nvfp4_layout_.stride)));
        host_sources[0] = blk + nvfp4_layout_.fc1_weights;
        host_sources[1] = blk + nvfp4_layout_.fc2_weights;
        host_sources[2] = blk + nvfp4_layout_.fc1_scales;
        host_sources[3] = blk + nvfp4_layout_.fc2_scales;
        host_sources[4] = blk + nvfp4_layout_.fc1_global_scale;
        host_sources[5] = blk + nvfp4_layout_.fc2_global_scale;
      } else {
        const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
        const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
        host_sources[0] = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[0]);
        host_sources[1] = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[1]);
        host_sources[2] = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[2]);
        host_sources[3] = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(candidate) * resident_bank_bytes_[3]);
        host_sources[4] = reinterpret_cast<const uint8_t*>(fc1_g_base + candidate);
        host_sources[5] = reinterpret_cast<const uint8_t*>(fc2_g_base + candidate);
      }
      bool used_staged_scales = false;
      auto staged_guard = gsl::finally([this, stream, &used_staged_scales]() noexcept {
        if (used_staged_scales) {
          RecordStagedScaleCompletion(stream);
        }
      });
      for (size_t bank = 0; bank < 6; ++bank) {
        const size_t slot_offset = resident_bank_offsets_[bank] + SafeInt<size_t>(target_slot) * resident_bank_bytes_[bank];
        const uint8_t* source = host_sources[bank];
        if (reuse) {
          const size_t landing_offset = SafeInt<size_t>(landing.slot) * resident_bank_bytes_[bank];
          source = stream_shared_->landing + stream_bank_offsets_[landing.buffer][bank] + landing_offset;
        }
        const bool need_sync_xpose = (int4_bank_mode_ || int2_bank_mode_) && !reuse && (bank == 2 || bank == 3);
        if (need_sync_xpose) {
          uint8_t* staged = AcquireStagedScaleBuffer(resident_bank_bytes_[bank]);
          CopyOrTransposeScaleBankToHost(bank, source, staged);
          source = staged;
          used_staged_scales = true;
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(slab + slot_offset, source, resident_bank_bytes_[bank],
                                             reuse ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, stream));
      }
      if (nvfp4_fc1_b_ && resident_fc1_bias_slab_) {
        const size_t bias_row_bytes = static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(uint16_t));
        const uint8_t* src_b =
            static_cast<const uint8_t*>(nvfp4_fc1_b_->DataRaw()) +
            static_cast<size_t>(SafeInt<size_t>(candidate) * bias_row_bytes);
        uint8_t* dst_b =
            resident_fc1_bias_slab_.get() + static_cast<size_t>(SafeInt<size_t>(target_slot) * bias_row_bytes);
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice, stream));
      }
    } else {
      const uint8_t* block = host_complement_mode_
                                 ? (complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(host_cand_slot) * complement_stride_))
                                 : (use_ssd ? ssd_lease.data
                                            : (expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(candidate) * shared_layout_.stride)));
      const std::array<size_t, 5> sources{shared_layout_.fc1_weights, shared_layout_.fc2_weights,
                                          shared_layout_.fc1_scales, shared_layout_.fc2_scales, shared_layout_.fc1_bias};
      for (size_t bank = 0; bank < sources.size(); ++bank) {
        const size_t slot_offset = resident_bank_offsets_[bank] + SafeInt<size_t>(target_slot) * resident_bank_bytes_[bank];
        const uint8_t* source = block + sources[bank];
        if (reuse) {
          const size_t landing_offset = SafeInt<size_t>(landing.slot) * resident_bank_bytes_[bank];
          source = stream_shared_->landing + stream_bank_offsets_[landing.buffer][bank] + landing_offset;
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(slab + slot_offset, source, resident_bank_bytes_[bank],
                                             reuse ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, stream));
      }
    }
    if (use_ssd) {
      CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
      ssd_lease_guard.MarkDeviceReadsComplete();
      ssd_lease_guard.Release();
      if (host_cache_bytes_ > 0) {
        host_slot_table_dirty_ = true;
        if (!SwapHostCandidateForVictim(candidate, evicted, intact_victim_slot, stream)) {
          file_expert_store_.Evict(candidate);
          if (evicted >= 0) {
            const int32_t ev_id = static_cast<int32_t>(evicted);
            file_expert_store_.Prefetch(&ev_id, 1, ++ssd_prefetch_gen_);
          }
        }
      }
    }
    if (host_complement_mode_) {
      CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
      if (evicted >= 0 && host_evict_slot >= 0) {
        expert_host_slot_[evicted] = host_evict_slot;
        host_slot_expert_[host_evict_slot] = evicted;
        ++complement_eviction_writebacks_;
      }
      if (host_cand_slot >= 0) {
        expert_host_slot_[candidate] = -1;
        host_slot_expert_[host_cand_slot] = -1;
      }
    }

    if (reuse && stream_shared_->promotion_read_done[landing.buffer] != nullptr) {
      CUDA_RETURN_IF_ERROR(cudaEventRecord(stream_shared_->promotion_read_done[landing.buffer], stream));
      stream_shared_->bank_has_promotion[landing.buffer] = true;
    }

    if (evicted >= 0) {
      expert_slot_[evicted] = -1;
    } else {
      ++active_residents;
    }
    slot_expert_[target_slot] = candidate;
    expert_slot_[candidate] = target_slot;
    slot_table_dirty_ = true;
    ++placement_epoch_;
    ++resident_promoted_;
    if (reuse) ++stream_reused_promotions_;
  }
  return Status::OK();
}

// File-mapped banks fault each 4 KiB page into the working set the first time a CPU expert reads it, and faults of one
// process serialize on its working-set lock, so a decode step whose cold experts are not mapped yet stalls every pool
// worker. Locking an expert's bank ranges maps all of its pages in one call and keeps them through working-set trims.
// The first call locks every expert the GPU does not hold; later calls lock experts that became cold since. Disabled
// (ORT_QMOE_CPU_EXPERT_LOCK=0) or capped (ORT_QMOE_CPU_EXPERT_LOCK_MIB, default 60% of RAM for the process).
void QMoEOffload::LockCpuExpertPages(const int* experts, size_t count) const {
#if defined(_WIN32)
  if (cpu_lock_disabled_) return;
  const bool first = cpu_locked_experts_.empty();
  if (first) {
    static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_CPU_EXPERT_LOCK", 1) != 0;
    if (!enabled || !relu2_mode_ || expert_blocks_ != nullptr || all_expert_banks_registered_ ||
        host_complement_mode_ || nvfp4_fc1_w_ == nullptr || EffectiveFileExpertStore().IsInitialized()) {
      cpu_lock_disabled_ = true;
      return;
    }
    cpu_locked_experts_.assign(static_cast<size_t>(num_experts_), 0);
  }
  InlinedVector<int> todo;
  if (first) {
    const auto& slot_of = EffectiveExpertSlot();
    for (int e = 0; e < num_experts_; ++e) {
      if (static_cast<size_t>(e) >= slot_of.size() || slot_of[e] < 0) todo.push_back(e);
    }
  }
  for (size_t i = 0; i < count; ++i) {
    const int e = experts[i];
    if (e >= 0 && e < num_experts_ && !cpu_locked_experts_[static_cast<size_t>(e)]) todo.push_back(e);
  }
  if (todo.empty()) return;
  const uint8_t* bank_base[4] = {static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
                                 static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
                                 static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
                                 static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw())};
  const size_t per_expert =
      resident_bank_bytes_[0] + resident_bank_bytes_[1] + resident_bank_bytes_[2] + resident_bank_bytes_[3];
  static const size_t cap = [] {
    const int mib = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_CPU_EXPERT_LOCK_MIB", -1);
    if (mib >= 0) return static_cast<size_t>(mib) << 20;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? static_cast<size_t>(ms.ullTotalPhys / 10 * 6) : size_t{0};
  }();
  const auto t0 = std::chrono::steady_clock::now();
  size_t locked_now = 0;
  unsigned long error = 0;
  const char* stop = nullptr;
  std::vector<WIN32_MEMORY_RANGE_ENTRY> background;
  {
    std::lock_guard<std::mutex> lk(g_cpu_expert_lock_mutex);
    for (const int e : todo) {
      if (cpu_locked_experts_[static_cast<size_t>(e)]) continue;
      if (g_cpu_expert_locked_bytes + per_expert > cap) {
        stop = "cap";
        break;
      }
      if (!EnsureWorkingSetMinimumFor(g_cpu_expert_locked_bytes + per_expert)) {
        error = GetLastError();
        stop = "working-set minimum";
        break;
      }
      bool ok = true;
      for (int b = 0; b < 4; ++b) {
        void* base = const_cast<uint8_t*>(bank_base[b] + static_cast<size_t>(e) * resident_bank_bytes_[b]);
        if (first) {
          background.push_back({base, resident_bank_bytes_[b]});
        } else if (!VirtualLock(base, resident_bank_bytes_[b])) {
          ok = false;
          error = GetLastError();
        }
      }
      if (!ok) {
        stop = "VirtualLock";
        break;
      }
      cpu_locked_experts_[static_cast<size_t>(e)] = 1;
      g_cpu_expert_locked_bytes += per_expert;
      cpu_locked_bytes_ += per_expert;
      locked_now += per_expert;
    }
  }
  if (stop != nullptr) cpu_lock_disabled_ = true;
  // The first lock covers about a GiB a layer; a background thread maps and pins it while the session continues.
  CpuExpertPageLocker::Instance().Post(this, std::move(background));
  if (resident_log_ && (first || stop != nullptr)) {
    std::fprintf(stderr,
                 "QMoEOffload cpu expert lock layer=%lld %s %zu MiB in %lld ms, process total=%zu MiB%s%s "
                 "(error %lu)\n",
                 static_cast<long long>(layer_index_), first ? "queued" : "locked", locked_now >> 20,
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                            std::chrono::steady_clock::now() - t0)
                                            .count()),
                 g_cpu_expert_locked_bytes >> 20, stop != nullptr ? ", stopped at " : "", stop != nullptr ? stop : "",
                 error);
  }
#else
  ORT_UNUSED_PARAMETER(experts);
  ORT_UNUSED_PARAMETER(count);
#endif
}

template <typename ActT, typename ParallelRunner>
int QMoEOffload::RunColdExperts(CpuWork& work, int group_count, const ActT* host_input, int tile_rows, ActT* host_result,
                                int* host_cpu_ids, bool compact, ParallelRunner&& run_parallel,
                                const char* skip_experts, bool monotonic_ticket_runner) const {
  using ExpertCall = CpuWork::ExpertCall;
  const qmoe_shared::SwiGluParams activation{activation_alpha_, activation_beta_, swiglu_limit_, is_situ_};
  const size_t call_rows = qmoe_shared::kMaxRowsPerCall;
  auto& eff_store = EffectiveFileExpertStore();
  const bool eff_has_bounded_cache = EffectiveHasBoundedHostCache();
  const size_t group_calls = eff_store.IsInitialized()
                                 ? std::min(static_cast<size_t>(group_count), eff_store.CacheSlots())
                                 : static_cast<size_t>(group_count);
  auto& expert_routes = work.expert_routes;
  auto& calls = work.calls;
  int cpu_rows_written = 0;
  calls.clear();
  for (int expert = 0; expert < num_experts_; ++expert) {
    if (skip_experts && skip_experts[expert]) continue;
    const size_t assigned = expert_routes[expert].size();
    for (size_t first = 0; first < assigned; first += call_rows) {
      calls.push_back({expert, first, static_cast<int>(std::min(call_rows, assigned - first))});
    }
  }
  if (calls.empty()) {
    return 0;
  }
  ORT_ENFORCE(!(v4_planned_mode_ &&
                v4_policy_.cpu_execution == onnxruntime::moe_offload::CpuExecutionMode::kDisabled),
              "QMoEOffload CPU cold expert execution is forbidden when session.moe.offload.cpu_execution='disabled'.");
  const size_t max_group = std::min(group_calls, calls.size());
  const size_t need_reordered = SafeInt<size_t>(max_group) * call_rows * hidden_size_;
  const size_t need_inter = SafeInt<size_t>(max_group) * call_rows * inter_size_;
  const size_t need_result = SafeInt<size_t>(max_group) * call_rows * hidden_size_;
  if (work.reordered.size() < need_reordered) work.reordered.resize(need_reordered);
  if (work.intermediate.size() < need_inter) work.intermediate.resize(need_inter);
  if (work.result.size() < need_result) work.result.resize(need_result);
  cpu_expert_invocations_.fetch_add(calls.size(), std::memory_order_relaxed);
  const bool use_ssd = !host_complement_mode_ && eff_store.IsInitialized();
  if (relu2_mode_ && !use_ssd) {
    InlinedVector<int> call_experts;
    for (const auto& call : calls) {
      if (call_experts.empty() || call_experts.back() != call.expert) call_experts.push_back(call.expert);
    }
    LockCpuExpertPages(call_experts.data(), call_experts.size());
  }
#if defined(_WIN32)
  // Direct file-mapped banks: one batched prefetch of every cold expert of this call turns the demand faults of the
  // compute threads (small synchronous reads) into large queued reads, so experts not in RAM arrive in one round trip.
  if (!use_ssd && !expert_blocks_ && IsDirectMappedIntBank()) {
    // 0 = off, 1 = prefetch on the calling thread before compute, 2 (default) = prefetch on a helper thread overlapped
    // with compute.
    static const int decode_prefetch_mode =
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_DECODE_PREFETCH", 2);
    bool need_decode_prefetch = (decode_prefetch_mode == 1 || decode_prefetch_mode == 2);
    if (need_decode_prefetch && mapped_prefetched_once_.load(std::memory_order_relaxed) &&
        std::getenv("ORT_QMOE_WIN_DECODE_PREFETCH") == nullptr) {
      MEMORYSTATUSEX ms{};
      ms.dwLength = sizeof(ms);
      if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys >= (48ULL << 30) && ms.ullAvailPhys >= (4ULL << 30)) {
        need_decode_prefetch = false;
      }
    }
    if (need_decode_prefetch) {
      const uint8_t* bank_base[4] = {static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
                                     static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
                                     static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
                                     static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw())};
      MappedPrefetchRanges ranges;
      int last_expert = -1;
      for (const auto& call : calls) {
        if (call.expert == last_expert) continue;
        last_expert = call.expert;
        for (int b = 0; b < 4; ++b) {
          ranges.push_back({const_cast<uint8_t*>(bank_base[b] + static_cast<size_t>(call.expert) * resident_bank_bytes_[b]),
                            resident_bank_bytes_[b]});
        }
      }
      if (decode_prefetch_mode == 2) {
        MappedPrefetchService::Instance().Post(std::move(ranges), 0);
      } else {
        static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), static_cast<ULONG_PTR>(ranges.size()), ranges.data(), 0));
      }
    }
  }
#endif
  static const bool fc_cols_explicit =
      std::getenv("ORT_QMOE_SHARED_FC1_COLS") != nullptr || std::getenv("ORT_QMOE_SHARED_FC2_COLS") != nullptr;
  const int widened_fc1_tasks = (2 * inter_size_ + 255) / 256;
  const bool timed = cpu_timing_ && tile_rows <= std::max(4, async_max_tokens_);
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ns = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };
  const size_t token_Floats = SafeInt<size_t>(tile_rows) * hidden_size_;
  if (work.token_rows.size() < token_Floats) work.token_rows.resize(token_Floats);
  work.token_ready.assign(tile_rows, 0);

  auto make_nvfp4_view = [this](int expert, const uint8_t* override_blk = nullptr) -> qmoe_shared::Nvfp4ExpertView {
    qmoe_shared::Nvfp4ExpertView v{};
    v.bias_is_bf16 = is_bf16_;
    v.is_mxfp4 = mxfp4_mode_;
    const uint8_t* blk = override_blk;
    if (!blk && host_complement_mode_ && expert_host_slot_[expert] >= 0) {
      blk = complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(expert_host_slot_[expert]) * complement_stride_);
    } else if (!blk && expert_blocks_) {
      blk = expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(expert) * nvfp4_layout_.stride);
    }
    if (blk) {
      v.fc1_weights = blk + nvfp4_layout_.fc1_weights;
      v.fc1_scales = blk + nvfp4_layout_.fc1_scales;
      v.fc1_global_scale = *reinterpret_cast<const float*>(blk + nvfp4_layout_.fc1_global_scale);
      v.fc2_weights = blk + nvfp4_layout_.fc2_weights;
      v.fc2_scales = blk + nvfp4_layout_.fc2_scales;
      v.fc2_global_scale = *reinterpret_cast<const float*>(blk + nvfp4_layout_.fc2_global_scale);
      if (nvfp4_fc1_b_) {
        const size_t bias_off = SafeInt<size_t>(expert) * 2 * inter_size_;
        v.fc1_bias = reinterpret_cast<const uint16_t*>(nvfp4_fc1_b_->DataRaw()) + bias_off;
      }
      if (nvfp4_fc2_b_ && nvfp4_fc2_b_->Location().device.Type() == OrtDevice::CPU) {
        const size_t fc2_b_off = SafeInt<size_t>(expert) * hidden_size_;
        v.fc2_bias = reinterpret_cast<const uint16_t*>(nvfp4_fc2_b_->DataRaw()) + fc2_b_off;
      }
    } else {
      const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
      const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
      v.fc1_weights = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[0]);
      v.fc2_weights = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[1]);
      v.fc1_scales = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[2]);
      v.fc2_scales = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()) + static_cast<size_t>(SafeInt<size_t>(expert) * resident_bank_bytes_[3]);
      v.fc1_global_scale = fc1_g_base[expert];
      v.fc2_global_scale = fc2_g_base[expert];
      if (nvfp4_fc1_b_) {
        const size_t bias_off = SafeInt<size_t>(expert) * 2 * inter_size_;
        v.fc1_bias = reinterpret_cast<const uint16_t*>(nvfp4_fc1_b_->DataRaw()) + bias_off;
      }
      if (nvfp4_fc2_b_ && nvfp4_fc2_b_->Location().device.Type() == OrtDevice::CPU) {
        const size_t fc2_b_off = SafeInt<size_t>(expert) * hidden_size_;
        v.fc2_bias = reinterpret_cast<const uint16_t*>(nvfp4_fc2_b_->DataRaw()) + fc2_b_off;
      }
    }
    return v;
  };

  auto is_contiguous_token_range = [&](const InlinedVector<int>& assignments, size_t first_idx, int count, int t0) noexcept {
    for (int r = 1; r < count; ++r) {
      if ((assignments[first_idx + r] / static_cast<int>(k_)) != t0 + r) return false;
    }
    return true;
  };

  std::vector<qmoe_shared::ExpertBlockLease> group_ssd_leases;
  if (use_ssd) group_ssd_leases.resize(group_calls);
  static const bool per_expert_ready = []() {
    const char* env = std::getenv("ORT_QMOE_PER_EXPERT_READY");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();

  for (size_t first_call = 0; first_call < calls.size(); first_call += group_calls) {
    const auto t_prep = timed ? now() : std::chrono::steady_clock::time_point{};
    const ExpertCall* group = calls.data() + first_call;
    const int group_size = static_cast<int>(std::min(group_calls, calls.size() - first_call));
    InlinedVector<int32_t> group_expert_ids;
    InlinedVector<uint8_t> lease_held;
    InlinedVector<int> miss_load_slots;
    struct GroupLeaseGuard {
      qmoe_shared::FileExpertStore* store;
      InlinedVector<int32_t>* expert_ids;
      InlinedVector<uint8_t>* held;
      InlinedVector<int>* miss_slots;
      ~GroupLeaseGuard() noexcept {
        if (store && miss_slots && expert_ids && held) {
          for (int m_slot : *miss_slots) {
            if (m_slot >= 0 && static_cast<size_t>(m_slot) < expert_ids->size()) {
              static_cast<void>(store->FinishLoadExpert((*expert_ids)[m_slot], false, nullptr));
              (*held)[m_slot] = 0;
            }
          }
          miss_slots->clear();
        }
        if (store && held && expert_ids) {
          for (size_t s = 0; s < held->size(); ++s) {
            if ((*held)[s]) {
              store->ReleaseLease((*expert_ids)[s]);
              (*held)[s] = 0;
            }
          }
        }
      }
    } group_lease_guard{&eff_store, &group_expert_ids, &lease_held, &miss_load_slots};
    const bool allow_fused_miss_load =
        monotonic_ticket_runner && use_ssd && per_expert_ready &&
        static_cast<size_t>(group_size) <= CpuWork::kMaxGroupSlots &&
        static_cast<size_t>(group_size) <= eff_store.CacheSlots();
    if (use_ssd) {
      group_expert_ids.resize(group_size);
      lease_held.assign(static_cast<size_t>(group_size), 0);
      // Leases from the previous group were released; a pending load must not expose them to duplicate copies or
      // to view setup while background prefetch may be filling that cache slot for another expert.
      std::fill(group_ssd_leases.begin(), group_ssd_leases.begin() + group_size, qmoe_shared::ExpertBlockLease{});
      for (int slot = 0; slot < group_size; ++slot) {
        group_expert_ids[slot] = static_cast<int32_t>(group[slot].expert);
      }
      if (eff_store.TryAcquireGroupCached(
              group_expert_ids.data(), static_cast<size_t>(group_size), group_ssd_leases.data())) {
        std::fill(lease_held.begin(), lease_held.end(), uint8_t{1});
      } else {
        if (eff_has_bounded_cache) EffectiveScoreOwner()->host_slot_table_dirty_ = true;
        if (allow_fused_miss_load) {
          InlinedVector<int> sync_miss_slots;
          for (int slot = 0; slot < group_size; ++slot) {
            int dup_leader = -1;
            for (int prev = 0; prev < slot; ++prev) {
              if (group_expert_ids[prev] == group_expert_ids[slot]) {
                dup_leader = prev;
                break;
              }
            }
            if (dup_leader >= 0) {
              group_ssd_leases[slot] = group_ssd_leases[dup_leader];
              continue;
            }
            if (eff_store.TryAcquireCached(group_expert_ids[slot], &group_ssd_leases[slot])) {
              lease_held[slot] = 1;
            } else {
              const int st = eff_store.BeginLoadExpert(
                  group_expert_ids[slot], &work.slot_load_dst[slot], &group_ssd_leases[slot]);
              if (st == 0) {
                lease_held[slot] = 1;
              } else if (st == 1) {
                lease_held[slot] = 1;
                miss_load_slots.push_back(slot);
              } else {
                sync_miss_slots.push_back(slot);
              }
            }
          }
          for (int s : sync_miss_slots) {
            if (!eff_store.AcquireReady(group_expert_ids[s], &group_ssd_leases[s])) {
              ORT_THROW("QMoEOffload FileExpertStore AcquireReady failed for expert ", group_expert_ids[s]);
            }
            lease_held[s] = 1;
            for (int dup = s + 1; dup < group_size; ++dup) {
              if (group_expert_ids[dup] == group_expert_ids[s]) {
                group_ssd_leases[dup] = group_ssd_leases[s];
              }
            }
          }
        } else if (group_size > 1 && static_cast<size_t>(group_size) <= eff_store.CacheSlots()) {
          InlinedVector<int> miss_slots;
          for (int slot = 0; slot < group_size; ++slot) {
            if (eff_store.TryAcquireCached(group_expert_ids[slot], &group_ssd_leases[slot])) {
              lease_held[slot] = 1;
            } else {
              miss_slots.push_back(slot);
            }
          }
          auto acquire_task = [&](ptrdiff_t idx) noexcept {
            const int s = miss_slots[static_cast<size_t>(idx)];
            lease_held[s] = eff_store.AcquireReady(group_expert_ids[s], &group_ssd_leases[s]) ? 1 : 0;
          };
          if (miss_slots.size() > 1) {
            run_parallel(static_cast<ptrdiff_t>(miss_slots.size()), acquire_task);
          } else if (!miss_slots.empty()) {
            acquire_task(0);
          }
          for (int slot = 0; slot < group_size; ++slot) {
            if (!lease_held[slot]) {
              // Worker jobs must not throw. The guard releases acquisitions after the workers join.
              ORT_THROW("QMoEOffload FileExpertStore AcquireReady failed for expert ", group_expert_ids[slot]);
            }
          }
        } else {
          ORT_ENFORCE(eff_store.AcquireGroupReady(
                          group_expert_ids.data(), static_cast<size_t>(group_size), group_ssd_leases.data()),
                      "QMoEOffload FileExpertStore AcquireGroupReady failed.");
          std::fill(lease_held.begin(), lease_held.end(), uint8_t{1});
        }
      }
      const size_t next_first = first_call + static_cast<size_t>(group_size);
      if (next_first < calls.size()) {
        const size_t next_size = std::min(group_calls, calls.size() - next_first);
        InlinedVector<int32_t> next_ids;
        next_ids.reserve(next_size);
        for (size_t s = 0; s < next_size; ++s) {
          next_ids.push_back(static_cast<int32_t>(calls[next_first + s].expert));
        }
        eff_store.Prefetch(next_ids.data(), next_ids.size(), ++EffectiveScoreOwner()->ssd_prefetch_gen_);
      }
    }
    constexpr int kReadyDoneVal = qmoe_shared::FileExpertStore::kLoadChunksPerExpert + 1;
    // A pending load owns its cache slot only through slot_load_dst; any lease still visible here would let view
    // setup read a slot that background prefetch may be refilling for another expert.
    for (int m_slot : miss_load_slots) {
      for (int s = m_slot; s < group_size; ++s) {
        ORT_ENFORCE(group_expert_ids[s] != group_expert_ids[m_slot] || group_ssd_leases[s].data == nullptr,
                    "QMoEOffload pending expert load exposes a stale cache lease for expert ", group_expert_ids[m_slot]);
      }
    }
    for (int slot = 0; slot < group_size; ++slot) {
      const auto& assignments = expert_routes[group[slot].expert];
      const int cnt = group[slot].count;
      const int t0 = assignments[group[slot].first] / static_cast<int>(k_);
      const bool contiguous_tokens = is_contiguous_token_range(assignments, group[slot].first, cnt, t0);
      for (int row = 0; row < cnt; ++row) {
        const int token = assignments[group[slot].first + row] / static_cast<int>(k_);
        float* token_row = work.token_rows.data() + static_cast<size_t>(token) * hidden_size_;
        if (!work.token_ready[token]) {
          if (int3_bank_mode_ || relu2_mode_) {
            ActToFloatRow(host_input + static_cast<size_t>(token) * hidden_size_, token_row, hidden_size_);
          } else {
            ActToFloatRow(host_input + static_cast<size_t>(token) * hidden_size_, work.natural.data(), hidden_size_);
            if (int2_bank_mode_) {
              qmoe_shared::ReorderInt2ActivationRow(work.natural.data(), token_row, hidden_size_);
            } else if (nvfp4_mode_ && !int4_bank_mode_) {
              qmoe_shared::ReorderNvfp4ActivationRow(work.natural.data(), token_row, hidden_size_);
            } else {
              qmoe_shared::ReorderActivationRow(work.natural.data(), token_row, hidden_size_);
            }
          }
          work.token_ready[token] = 1;
        }
        if (!contiguous_tokens) {
          std::memcpy(work.reordered.data() + (slot * call_rows + row) * hidden_size_, token_row,
                      static_cast<size_t>(hidden_size_) * sizeof(float));
        }
      }
      if (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots) {
        work.fc1_done[slot].value.store(0, std::memory_order_relaxed);
        work.slot_ready[slot].value.store(kReadyDoneVal, std::memory_order_relaxed);
        work.slot_act_in[slot] = contiguous_tokens
                                     ? (work.token_rows.data() + static_cast<size_t>(t0) * hidden_size_)
                                     : (work.reordered.data() + slot * call_rows * hidden_size_);
        if (nvfp4_mode_ && (!use_ssd || group_ssd_leases[slot].data != nullptr)) {
          work.slot_view[slot] = make_nvfp4_view(group[slot].expert, use_ssd ? group_ssd_leases[slot].data : nullptr);
        }
      }
    }
    for (int m_slot : miss_load_slots) {
      for (int s = m_slot; s < group_size; ++s) {
        if (group_expert_ids[s] == group_expert_ids[m_slot]) {
          work.slot_ready[s].value.store(0, std::memory_order_relaxed);
        }
      }
    }
    const bool small_int_bank_inter = (int3_bank_mode_ || int4_bank_mode_) && !int2_bank_mode_ && (2 * inter_size_ <= 1024);
    const int widened_fc2_cols = std::max(fc2_cols_, 512);
    const int widened_fc2_tasks = (hidden_size_ + widened_fc2_cols - 1) / widened_fc2_cols;
    const bool can_widen_ram_tiles = !use_ssd && !fc_cols_explicit && !deterministic_replay_ && cpu_threads_ >= 8;
    const bool widen_fc1_tiles =
        can_widen_ram_tiles &&
        (small_int_bank_inter
             ? (group_size >= 6 &&
                static_cast<size_t>(group_size) * static_cast<size_t>(widened_fc1_tasks) >=
                    static_cast<size_t>(cpu_threads_) * 2)
             : (calls.size() >= 6));
    const bool widen_fc2_tiles =
        can_widen_ram_tiles &&
        (small_int_bank_inter
             ? (group_size >= 6 &&
                static_cast<size_t>(group_size) * static_cast<size_t>(widened_fc2_tasks) >=
                    static_cast<size_t>(cpu_threads_) * 2)
             : (calls.size() >= 6));
    const int eff_fc1_cols = widen_fc1_tiles ? std::max(fc1_cols_, 256) : fc1_cols_;
    const int eff_fc2_cols = widen_fc2_tiles ? widened_fc2_cols : fc2_cols_;
    const int fc1_width = fc1_mult_ * inter_size_;
    const int fc1_tasks = (fc1_width + eff_fc1_cols - 1) / eff_fc1_cols;
    const int fc2_tasks = (hidden_size_ + eff_fc2_cols - 1) / eff_fc2_cols;
    const float relu2_softcap = std::isfinite(swiglu_limit_) && swiglu_limit_ > 0.0f ? swiglu_limit_ : 0.0f;
    const auto t_fc1 = timed ? now() : std::chrono::steady_clock::time_point{};
    auto fc1_task_for_slot = [&](int slot, int col_tile) {
      const int begin = col_tile * eff_fc1_cols;
      const int end = std::min(begin + eff_fc1_cols, fc1_width);
      const int cnt = group[slot].count;
      const float* act_in = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                                ? work.slot_act_in[slot]
                                : (work.reordered.data() + slot * call_rows * hidden_size_);
      const uint8_t* ssd_blk = use_ssd ? group_ssd_leases[slot].data : nullptr;
      if (int3_bank_mode_) {
        const auto nv_view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                                 ? work.slot_view[slot]
                                 : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Int3ExpertView i3v{};
        i3v.fc1_weights = nv_view.fc1_weights;
        i3v.fc1_scales = reinterpret_cast<const uint16_t*>(nv_view.fc1_scales);
        i3v.fc1_bias = nv_view.fc1_bias;
        i3v.fc2_weights = nv_view.fc2_weights;
        i3v.fc2_scales = reinterpret_cast<const uint16_t*>(nv_view.fc2_scales);
        i3v.fc2_bias = nv_view.fc2_bias;
        i3v.block_size = int3_block_size_;
        i3v.scale_is_bf16 = is_bf16_;
        i3v.bias_is_bf16 = is_bf16_;
        qmoe_shared::Int3Fc1SwiGluRange(
            hidden_size_, inter_size_, i3v, act_in,
            cnt, activation, work.intermediate.data() + slot * call_rows * inter_size_,
            begin, end, false, /*bf16_boundaries=*/is_bf16_, /*fp16_boundaries=*/!is_bf16_);
      } else if (int2_bank_mode_) {
        const auto nv_view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                                 ? work.slot_view[slot]
                                 : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Int2ExpertView i2v{};
        i2v.fc1_weights = nv_view.fc1_weights;
        i2v.fc1_scales = reinterpret_cast<const uint16_t*>(nv_view.fc1_scales);
        i2v.fc1_bias = nv_view.fc1_bias;
        i2v.fc2_weights = nv_view.fc2_weights;
        i2v.fc2_scales = reinterpret_cast<const uint16_t*>(nv_view.fc2_scales);
        i2v.fc2_bias = nv_view.fc2_bias;
        i2v.block_size = int2_block_size_;
        i2v.scales_are_block_major = false;
        i2v.weights_are_prepacked = true;
        i2v.scale_is_bf16 = is_bf16_;
        i2v.bias_is_bf16 = is_bf16_;
        qmoe_shared::Int2Fc1SwiGluRange(
            hidden_size_, inter_size_, i2v, act_in,
            cnt, activation, work.intermediate.data() + slot * call_rows * inter_size_,
            begin, end, false, /*bf16_boundaries=*/is_bf16_, /*fp16_boundaries=*/!is_bf16_);
      } else if (int4_bank_mode_) {
        const auto nv_view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                                 ? work.slot_view[slot]
                                 : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Int4ExpertView iv{};
        iv.fc1_weights = nv_view.fc1_weights;
        iv.fc1_scales = reinterpret_cast<const uint16_t*>(nv_view.fc1_scales);
        iv.fc1_bias = nv_view.fc1_bias;
        iv.fc2_weights = nv_view.fc2_weights;
        iv.fc2_scales = reinterpret_cast<const uint16_t*>(nv_view.fc2_scales);
        iv.fc2_bias = nv_view.fc2_bias;
        iv.scales_are_block_major = false;
        iv.weights_are_prepacked = true;
        iv.scale_is_bf16 = is_bf16_;
        iv.bias_is_bf16 = is_bf16_;
        qmoe_shared::Int4Fc1SwiGluRange(
            hidden_size_, inter_size_, iv, act_in,
            cnt, activation, work.intermediate.data() + slot * call_rows * inter_size_,
            begin, end, false, /*bf16_boundaries=*/is_bf16_, /*fp16_boundaries=*/!is_bf16_);
      } else if (relu2_mode_) {
        const auto view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                              ? work.slot_view[slot]
                              : make_nvfp4_view(group[slot].expert, ssd_blk);
        Mxfp4NPackedCpuRange(view.fc1_weights, view.fc1_scales, view.fc1_global_scale, hidden_size_, inter_size_,
                             act_in, cnt, hidden_size_,
                             work.intermediate.data() + slot * call_rows * inter_size_ + begin, inter_size_, begin,
                             end, /*relu2=*/true, relu2_softcap, is_bf16_);
      } else if (nvfp4_mode_) {
        const auto view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                              ? work.slot_view[slot]
                              : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Nvfp4Fc1SwiGluRange(
            hidden_size_, inter_size_, view, act_in,
            cnt, activation, work.intermediate.data() + slot * call_rows * inter_size_,
            begin, end, false, /*bf16_boundaries=*/is_bf16_, /*fp16_boundaries=*/!is_bf16_);
      } else {
        const int exp = group[slot].expert;
        const uint8_t* block = ssd_blk ? ssd_blk
                                       : (host_complement_mode_
                                              ? (complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(expert_host_slot_[exp]) * complement_stride_))
                                              : (expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(exp) * shared_layout_.stride)));
        qmoe_shared::Fc1SwiGluRange(shared_layout_, block, act_in,
                                    cnt, activation,
                                    work.intermediate.data() + slot * call_rows * inter_size_, begin, end,
                                    false, cpu_fp16_boundaries_);
      }
    };
    auto fc1_task = [&](ptrdiff_t task) {
      fc1_task_for_slot(static_cast<int>(task) / fc1_tasks, static_cast<int>(task) % fc1_tasks);
    };
    int slot_compact_row_base[CpuWork::kMaxGroupSlots]{};
    const int group_compact_row_base = cpu_rows_written;
    if (compact) {
      for (int slot = 0; slot < group_size; ++slot) {
        if (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots) {
          slot_compact_row_base[slot] = cpu_rows_written;
        }
        const auto& assignments = expert_routes[group[slot].expert];
        for (int row = 0; row < group[slot].count; ++row) {
          host_cpu_ids[cpu_rows_written++] = assignments[group[slot].first + row];
        }
      }
    }
    auto fc2_task_for_slot = [&](int slot, int col_tile) {
      const int begin = col_tile * eff_fc2_cols;
      const int end = std::min(begin + eff_fc2_cols, hidden_size_);
      const uint8_t* ssd_blk = use_ssd ? group_ssd_leases[slot].data : nullptr;
      if (int3_bank_mode_) {
        const auto nv_view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                                 ? work.slot_view[slot]
                                 : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Int3ExpertView i3v{};
        i3v.fc1_weights = nv_view.fc1_weights;
        i3v.fc1_scales = reinterpret_cast<const uint16_t*>(nv_view.fc1_scales);
        i3v.fc1_bias = nv_view.fc1_bias;
        i3v.fc2_weights = nv_view.fc2_weights;
        i3v.fc2_scales = reinterpret_cast<const uint16_t*>(nv_view.fc2_scales);
        i3v.fc2_bias = nv_view.fc2_bias;
        i3v.block_size = int3_block_size_;
        i3v.scale_is_bf16 = is_bf16_;
        i3v.bias_is_bf16 = is_bf16_;
        qmoe_shared::Int3Fc2Range(
            hidden_size_, inter_size_, i3v, work.intermediate.data() + slot * call_rows * inter_size_,
            group[slot].count, work.result.data() + slot * call_rows * hidden_size_,
            begin, end, false, /*apply_bias=*/(i3v.fc2_bias != nullptr));
      } else if (int2_bank_mode_) {
        const auto nv_view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                                 ? work.slot_view[slot]
                                 : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Int2ExpertView i2v{};
        i2v.fc1_weights = nv_view.fc1_weights;
        i2v.fc1_scales = reinterpret_cast<const uint16_t*>(nv_view.fc1_scales);
        i2v.fc1_bias = nv_view.fc1_bias;
        i2v.fc2_weights = nv_view.fc2_weights;
        i2v.fc2_scales = reinterpret_cast<const uint16_t*>(nv_view.fc2_scales);
        i2v.fc2_bias = nv_view.fc2_bias;
        i2v.block_size = int2_block_size_;
        i2v.scales_are_block_major = false;
        i2v.weights_are_prepacked = true;
        i2v.scale_is_bf16 = is_bf16_;
        i2v.bias_is_bf16 = is_bf16_;
        qmoe_shared::Int2Fc2Range(
            hidden_size_, inter_size_, i2v, work.intermediate.data() + slot * call_rows * inter_size_,
            group[slot].count, work.result.data() + slot * call_rows * hidden_size_,
            begin, end, false, /*apply_bias=*/false);
      } else if (int4_bank_mode_) {
        const auto nv_view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                                 ? work.slot_view[slot]
                                 : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Int4ExpertView iv{};
        iv.fc1_weights = nv_view.fc1_weights;
        iv.fc1_scales = reinterpret_cast<const uint16_t*>(nv_view.fc1_scales);
        iv.fc1_bias = nv_view.fc1_bias;
        iv.fc2_weights = nv_view.fc2_weights;
        iv.fc2_scales = reinterpret_cast<const uint16_t*>(nv_view.fc2_scales);
        iv.fc2_bias = nv_view.fc2_bias;
        iv.scales_are_block_major = false;
        iv.weights_are_prepacked = true;
        iv.scale_is_bf16 = is_bf16_;
        iv.bias_is_bf16 = is_bf16_;
        qmoe_shared::Int4Fc2Range(
            hidden_size_, inter_size_, iv, work.intermediate.data() + slot * call_rows * inter_size_,
            group[slot].count, work.result.data() + slot * call_rows * hidden_size_,
            begin, end, false, /*apply_bias=*/false);
      } else if (relu2_mode_) {
        const auto view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                              ? work.slot_view[slot]
                              : make_nvfp4_view(group[slot].expert, ssd_blk);
        Mxfp4NPackedCpuRange(view.fc2_weights, view.fc2_scales, view.fc2_global_scale, inter_size_, hidden_size_,
                             work.intermediate.data() + slot * call_rows * inter_size_, group[slot].count,
                             inter_size_, work.result.data() + slot * call_rows * hidden_size_ + begin, hidden_size_,
                             begin, end, /*relu2=*/false, 0.0f, is_bf16_);
      } else if (nvfp4_mode_) {
        const auto view = (static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots)
                              ? work.slot_view[slot]
                              : make_nvfp4_view(group[slot].expert, ssd_blk);
        qmoe_shared::Nvfp4Fc2Range(
            hidden_size_, inter_size_, view, work.intermediate.data() + slot * call_rows * inter_size_,
            group[slot].count, work.result.data() + slot * call_rows * hidden_size_,
            begin, end, false, /*apply_bias=*/false, /*round_scale_bf16=*/is_bf16_);
      } else {
        const int exp = group[slot].expert;
        const uint8_t* block = ssd_blk ? ssd_blk
                                       : (host_complement_mode_
                                              ? (complement_host_slab_.get() + static_cast<size_t>(SafeInt<size_t>(expert_host_slot_[exp]) * complement_stride_))
                                              : (expert_blocks_->Data<uint8_t>() + static_cast<size_t>(SafeInt<size_t>(exp) * shared_layout_.stride)));
        qmoe_shared::Fc2Range(shared_layout_, block, work.intermediate.data() + slot * call_rows * inter_size_,
                              group[slot].count, work.result.data() + slot * call_rows * hidden_size_,
                              begin, end, false, false);
      }
      const int col_count = end - begin;
      if (compact && static_cast<size_t>(slot) < CpuWork::kMaxGroupSlots) {
        const int base_row = slot_compact_row_base[slot];
        for (int row = 0; row < group[slot].count; ++row) {
          const size_t destination = SafeInt<size_t>(static_cast<size_t>(base_row + row)) * hidden_size_ + begin;
          const float* source = work.result.data() + (slot * call_rows + row) * hidden_size_ + begin;
          FloatToActRow(source, host_result + destination, col_count);
        }
      } else if (!compact) {
        const auto& assignments = expert_routes[group[slot].expert];
        for (int row = 0; row < group[slot].count; ++row) {
          const int route = assignments[group[slot].first + row];
          const size_t expanded_row = SafeInt<size_t>(route % static_cast<int>(k_)) * tile_rows +
                                      route / static_cast<int>(k_);
          const size_t destination = expanded_row * hidden_size_ + begin;
          const float* source = work.result.data() + (slot * call_rows + row) * hidden_size_ + begin;
          FloatToActRow(source, host_result + destination, col_count);
        }
      }
    };
    auto fc2_task = [&](ptrdiff_t task) {
      fc2_task_for_slot(static_cast<int>(task) / fc2_tasks, static_cast<int>(task) % fc2_tasks);
    };
    std::chrono::steady_clock::time_point t_fc2{};
    const ptrdiff_t total_fc1 = static_cast<ptrdiff_t>(group_size) * fc1_tasks;
    const ptrdiff_t total_fc2 = static_cast<ptrdiff_t>(group_size) * fc2_tasks;
    bool group_ok = true;
    if (monotonic_ticket_runner && use_ssd && per_expert_ready &&
        static_cast<size_t>(group_size) <= CpuWork::kMaxGroupSlots) {
      auto on_slot_lease_ready = [&](int s, const qmoe_shared::ExpertBlockLease& lease) {
        if (nvfp4_mode_) {
          work.slot_view[s] = make_nvfp4_view(group[s].expert, lease.data);
        }
      };
      group_ok = qmoe_shared::RunReadyFirstFusedColdExpertGroup<CpuWork::kMaxGroupSlots>(
          eff_store, group_size, use_ssd ? group_expert_ids.data() : nullptr,
          miss_load_slots.data(), miss_load_slots.size(), work.slot_load_dst.data(),
          use_ssd ? group_ssd_leases.data() : nullptr, use_ssd ? lease_held.data() : nullptr,
          fc1_tasks, fc2_tasks, work.slot_ready.get(), work.fc1_done.get(),
          on_slot_lease_ready, fc1_task_for_slot, fc2_task_for_slot, run_parallel);
      t_fc2 = timed ? now() : std::chrono::steady_clock::time_point{};
    } else if (monotonic_ticket_runner && !use_ssd && !deterministic_replay_ &&
               static_cast<size_t>(group_size) <= CpuWork::kMaxGroupSlots) {
      auto fused_ram_task = [&](ptrdiff_t task) {
        if (task < total_fc1) {
          const int slot = static_cast<int>(task) / fc1_tasks;
          const int col_tile = static_cast<int>(task) % fc1_tasks;
          fc1_task_for_slot(slot, col_tile);
          work.fc1_done[slot].value.fetch_add(1, std::memory_order_acq_rel);
        } else {
          const ptrdiff_t fc2_idx = task - total_fc1;
          const int slot = static_cast<int>(fc2_idx) / fc2_tasks;
          const int col_tile = static_cast<int>(fc2_idx) % fc2_tasks;
          while (work.fc1_done[slot].value.load(std::memory_order_acquire) < fc1_tasks) {
#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
            _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
          }
          fc2_task_for_slot(slot, col_tile);
        }
      };
      run_parallel(total_fc1 + total_fc2, fused_ram_task);
      t_fc2 = timed ? now() : std::chrono::steady_clock::time_point{};
    } else {
      run_parallel(total_fc1, fc1_task);
      t_fc2 = timed ? now() : std::chrono::steady_clock::time_point{};
      run_parallel(total_fc2, fc2_task);
    }
    if (use_ssd) {
      for (int slot = 0; slot < group_size; ++slot) {
        if (lease_held[slot]) {
          eff_store.ReleaseLease(group_expert_ids[slot]);
          lease_held[slot] = 0;
        }
      }
      miss_load_slots.clear();
      ORT_ENFORCE(group_ok, "QMoEOffload FileExpertStore parallel chunk load failed.");
    }
    const auto t_write = timed ? now() : std::chrono::steady_clock::time_point{};
    if (compact && static_cast<size_t>(group_size) > CpuWork::kMaxGroupSlots) {
      for (size_t slot = CpuWork::kMaxGroupSlots; slot < static_cast<size_t>(group_size); ++slot) {
        int base_row = group_compact_row_base;
        for (size_t prev = 0; prev < slot; ++prev) base_row += group[prev].count;
        for (int row = 0; row < group[slot].count; ++row) {
          const size_t destination = SafeInt<size_t>(static_cast<size_t>(base_row + row)) * hidden_size_;
          const float* source = work.result.data() + (slot * call_rows + row) * hidden_size_;
          FloatToActRow(source, host_result + destination, hidden_size_);
        }
      }
    }
    if (timed) {
      const auto t_end = now();
      timing_prep_ns_ += ns(t_prep, t_fc1);
      timing_fc1_ns_ += ns(t_fc1, t_fc2);
      timing_fc2_ns_ += ns(t_fc2, t_write);
      timing_write_ns_ += ns(t_write, t_end);
    }
  }
  return cpu_rows_written;
}

Status QMoEOffload::ComputeShared(OpKernelContext* context) const {
  const auto* input = context->Input<Tensor>(0);
  const auto* router = context->Input<Tensor>(1);
  const Tensor* bias = v3_compact_shared_ ? context->Input<Tensor>(3)
                       : nvfp4_mode_      ? (context->Input<Tensor>(7) ? context->Input<Tensor>(7) : context->Input<Tensor>(24))
                                          : context->Input<Tensor>(24);
  const Tensor* phase = v3_compact_shared_ ? context->Input<Tensor>(4) : context->Input<Tensor>(25);

  const bool legacy_strict = shared_mode_ && !v3_compact_shared_ && !nvfp4_mode_ &&
                             ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_OPTIONAL_DIAGNOSTICS", 0) == 0;
  if (legacy_strict) {
    ORT_RETURN_IF_NOT(input && router && bias && phase && input->IsDataType<MLFloat16>() &&
                          router->IsDataType<MLFloat16>() && bias->IsDataType<MLFloat16>() && phase->IsDataType<int8_t>(),
                      "QMoEOffload shared mode requires FP16 input/router/bias and int8 token_phase.");
    for (const auto* tensor : {input, router, bias, phase}) {
      ORT_RETURN_IF_NOT(tensor->Location().device.Type() == OrtDevice::GPU,
                        "QMoEOffload shared activation/router/bias/phase must be on CUDA.");
    }
  } else {
    ORT_RETURN_IF_NOT(input && router, "QMoEOffload requires input and router_probs.");
    ORT_RETURN_IF_NOT(input->Location().device.Type() == OrtDevice::GPU &&
                          router->Location().device.Type() == OrtDevice::GPU,
                      "QMoEOffload input and router_probs must be on CUDA.");
    if (is_bf16_) {
      ORT_RETURN_IF_NOT(input->IsDataType<BFloat16>() &&
                            (router->IsDataType<BFloat16>() || router->IsDataType<float>() || router->IsDataType<MLFloat16>()),
                        "QMoEOffload BFloat16 kernel requires BFloat16 input and float/bf16/fp16 router_probs.");
    } else {
      ORT_RETURN_IF_NOT(input->IsDataType<MLFloat16>() &&
                            (router->IsDataType<MLFloat16>() || router->IsDataType<float>() || router->IsDataType<BFloat16>()),
                        "QMoEOffload MLFloat16 kernel requires MLFloat16 input and float/fp16/bf16 router_probs.");
    }
    if (routing_type_ == 1) {
      const Tensor* r_bias = context->Input<Tensor>(14);
      ORT_RETURN_IF_NOT(num_experts_ <= 512 && k_ <= 32,
                        "QMoEOffload sigmoid routing requires num_experts <= 512 and k <= 32.");
      ORT_RETURN_IF_NOT(!r_bias || (r_bias->Location().device.Type() == OrtDevice::GPU &&
                                    r_bias->Shape() == TensorShape({num_experts_}) &&
                                    (r_bias->IsDataType<float>() || r_bias->IsDataType<BFloat16>() || r_bias->IsDataType<MLFloat16>())),
                        "QMoEOffload optional input 14 (router_bias) must be a CUDA float/bf16/fp16 tensor of shape [num_experts].");
    }
    if (phase) {
      ORT_RETURN_IF_NOT(phase->IsDataType<int8_t>(), "QMoEOffload token_phase must be int8.");
    }
  }

  const auto& shape = input->Shape();
  if (legacy_strict) {
    ORT_RETURN_IF_NOT(shape.NumDimensions() == 2 && shape[1] == hidden_size_,
                      "QMoEOffload shared input must be packed [T,H].");
  } else {
    ORT_RETURN_IF_NOT((shape.NumDimensions() == 2 || shape.NumDimensions() == 3) &&
                          shape[shape.NumDimensions() - 1] == hidden_size_,
                      "QMoEOffload input must be [T,H] or [B,S,H].");
  }
  const int64_t rows = shape.NumDimensions() == 2
                           ? shape[0]
                           : static_cast<int64_t>(SafeInt<int64_t>(shape[0]) * shape[1]);
  ORT_RETURN_IF_NOT(rows >= 0 && SafeInt<int64_t>(rows) * k_ <= std::numeric_limits<int>::max() &&
                        router->Shape() == TensorShape({rows, num_experts_}) &&
                        (!bias || bias->Shape() == TensorShape({num_experts_, hidden_size_})) &&
                        (!phase || phase->Shape() == TensorShape({rows})),
                    "QMoEOffload shared input shapes are inconsistent.");

  auto* output = context->Output(0, shape);
  auto* row_output = context->Output(1, TensorShape({5, num_experts_}));
  auto* call_output = context->Output(2, TensorShape({5, num_experts_}));
  auto* count_output = context->Output(3, TensorShape({6}));
  if (legacy_strict) {
    ORT_RETURN_IF_NOT(row_output && call_output && count_output, "QMoEOffload shared statistics outputs are required.");
  }
  const size_t statistics_size = SafeInt<size_t>(5) * num_experts_;
  int32_t* route_rows = row_output ? row_output->MutableData<int32_t>() : nullptr;
  int32_t* route_calls = call_output ? call_output->MutableData<int32_t>() : nullptr;
  int32_t* counts = count_output ? count_output->MutableData<int32_t>() : nullptr;
  if (route_rows) std::fill_n(route_rows, statistics_size, 0);
  if (route_calls) std::fill_n(route_calls, statistics_size, 0);
  if (counts) std::fill_n(counts, 6, 0);

  const auto stream = Stream(context);
  cudaStreamCaptureStatus capture;
  CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture));
  const bool allow_capture = allow_cuda_graph_ && async_ && rows > 0 && rows <= async_max_tokens_;
  ORT_RETURN_IF(capture != cudaStreamCaptureStatusNone && !allow_capture,
                "QMoEOffload shared CPU execution cannot be captured.");
  if (rows == 0) return Status::OK();
  // A call too small to post lookahead jobs (decode) ends the prefill's loan of expert-cache memory.
  if (stream_lookahead_ && rows < StreamLookaheadMinRows() && capture == cudaStreamCaptureStatusNone &&
      stream_lookahead_->Loaned()) {
    ReturnStreamLookahead();
  }
  if (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SUPPRESS_PREFILL_SPIN", 0) == 1) {
    if (rows > async_max_tokens_) {
      qmoe::CpuBudgetGroup::Default().EnterPrefillOrAuxPhase(g_shared_spin_pool_ptr.load(std::memory_order_acquire));
    } else {
      qmoe::CpuBudgetGroup::Default().EnterDecodePhase(g_shared_spin_pool_ptr.load(std::memory_order_acquire));
    }
  }
  const bool full_gpu_fast_path =
      CanRunFullGpuFastPath(rows) &&
      (route_rows == nullptr) && (route_calls == nullptr) && (counts == nullptr) && (phase == nullptr);
  if ((async_ && rows <= async_max_tokens_) || full_gpu_fast_path) {
    return ComputeSharedAsync(context, input, router, bias, phase, output, route_rows, route_calls, counts,
                              static_cast<int>(rows));
  }
  if (layer_index_ == 0 && !IsInQMoEWarmup(session_controller_.get()) &&
      ConsumeQMoEPrefillNewTurn(session_controller_.get())) {
    g_step_prefill_remaining_tokens.store(0, std::memory_order_release);
    FinalizeQMoEPrefillAndSeedDecode(device_id_, stream, session_controller_.get());
  }
  if (nvfp4_mode_ && prefill_qmoe_ != nullptr) {
    if (async_in_flight_.load(std::memory_order_acquire)) {
      if (aux_stream_) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(aux_stream_));
      CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    }
    if (!pending_promotions_.empty()) {
      if (promo_stream_) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(promo_stream_));
      for (const auto& p : pending_promotions_) {
        if (p.evicted_expert >= 0 && p.victim_slot >= 0) {
          expert_slot_[p.evicted_expert] = -1;
          slot_expert_[p.victim_slot] = -1;
        }
        slot_expert_[p.target_slot] = p.candidate;
        expert_slot_[p.candidate] = p.target_slot;
        if (!host_complement_mode_ && file_expert_store_.IsInitialized() && p.holds_store_lease) {
          file_expert_store_.ReleaseLease(p.candidate);
        }
        ++placement_epoch_;
        ++resident_promoted_;
      }
      pending_promotions_.clear();
      slot_table_dirty_ = true;
    }
    return prefill_qmoe_->ComputeInternal(context);
  }

  std::shared_ptr<SharedLayerCache> borrowed_cache = shared_primary_cache_;
  if (!borrowed_cache && !v4_planned_mode_ && nvfp4_mode_ && resident_slots_ == 0 &&
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARE_TARGET_SLAB", 1) == 1) {
    const uint8_t* my_fc1_w = nvfp4_fc1_w_ ? static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()) : nullptr;
    const void* my_scope = session_controller_.get();
    if (my_fc1_w != nullptr && my_scope != nullptr) {
      auto locked = SharedLayerCache::FindMatching(
          device_id_, layer_index_, num_experts_, hidden_size_, inter_size_, my_fc1_w, my_scope);
      if (locked && locked->fc1_w_id == my_fc1_w && locked->session_scope == my_scope &&
          locked->slab_ptr != nullptr && locked->expert_slot_ptr != nullptr) {
        borrowed_cache = std::move(locked);
      }
    }
  }

  const bool resident = (resident_slots_ > 0) || (borrowed_cache != nullptr);
  const int eff_physical_slots = borrowed_cache
                                     ? (borrowed_cache->owner
                                            ? std::max(borrowed_cache->owner->physical_slots_,
                                                       borrowed_cache->owner->max_physical_slots_)
                                            : borrowed_cache->physical_slots)
                                     : std::max(physical_slots_, max_physical_slots_);
  const auto& eff_bank_offsets = borrowed_cache ? borrowed_cache->bank_offsets : resident_bank_offsets_;
  const InlinedVector<int>& eff_expert_slot = borrowed_cache ? *borrowed_cache->expert_slot_ptr : expert_slot_;
  int wave_experts = stream_wave_;
  auto wave_bank_offsets = stream_bank_offsets_;
  const bool streaming = stream_rows_ > 0 && rows >= stream_min_tokens_;
  int tile_limit = static_cast<int>(std::min<int64_t>(
      streaming ? stream_rows_ : max_sync_tile_tokens_, rows));
  int route_cap = SafeInt<int>(tile_limit) * static_cast<int>(k_);
  std::unique_lock<std::mutex> resident_lock;
  if (resident) resident_lock = std::unique_lock<std::mutex>(borrowed_cache && borrowed_cache->owner ? borrowed_cache->owner->mutex_ : mutex_);
  std::unique_lock<std::mutex> stream_lock;
  if (streaming) stream_lock = std::unique_lock<std::mutex>(stream_shared_->mutex);

  // Sync invocation also drains any prior async work on this node before touching shared score tables (F7).
  if (async_in_flight_.load(std::memory_order_acquire)) {
    if (aux_stream_) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(aux_stream_));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
  }
  if (doorbell_enabled_) {
    if (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host) {
      if (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host) {
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        while (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host) {
          std::this_thread::yield();
        }
      }
      decode_state_->launched_seq = *decode_state_->doorbell_done_host;
      decode_state_->last_promoted_seq = decode_state_->launched_seq;
      last_promoted_async_seq_ = async_launched_seq_;
    }
    DoorbellService::Instance().WaitForNodeIdle(this);
  }
  if (!pending_promotions_.empty()) {
    if (promo_stream_) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(promo_stream_));
    for (const auto& p : pending_promotions_) {
      if (p.evicted_expert >= 0 && p.victim_slot >= 0) {
        expert_slot_[p.evicted_expert] = -1;
        slot_expert_[p.victim_slot] = -1;
      }
      slot_expert_[p.target_slot] = p.candidate;
      expert_slot_[p.candidate] = p.target_slot;
      if (!host_complement_mode_ && file_expert_store_.IsInitialized()) {
        if (p.holds_store_lease) {
          file_expert_store_.ReleaseLease(p.candidate);
        }
        if (host_cache_bytes_ > 0) {
          host_slot_table_dirty_ = true;
          if (!SwapHostCandidateForVictim(p.candidate, p.evicted_expert, p.victim_slot,
                                          promo_stream_ ? promo_stream_ : stream)) {
            file_expert_store_.Evict(p.candidate);
            if (p.evicted_expert >= 0) {
              qmoe_shared::ExpertBlockLease ev_lease{};
              if (file_expert_store_.AcquireReady(p.evicted_expert, &ev_lease)) {
                file_expert_store_.ReleaseLease(p.evicted_expert);
              }
            }
          }
        }
      }
      ++placement_epoch_;
      ++resident_promoted_;
    }
    pending_promotions_.clear();
    slot_table_dirty_ = true;
  }
  ORT_RETURN_IF(async_failed_.load(std::memory_order_acquire),
                "QMoEOffload async CPU expert path failed earlier: ", async_error_message_);

  const size_t elem_size = sizeof(uint16_t);
  const bool has_bias = (bias != nullptr) || (fc2_bias_gpu_ != nullptr);
  const size_t effective_gpu_limit =
      streaming && !v4_planned_mode_ ? std::max(shared_gpu_limit_, stream_gpu_limit_) : shared_gpu_limit_;
  const size_t effective_pinned_limit =
      streaming && !v4_planned_mode_ ? std::max(shared_pinned_limit_, stream_pinned_limit_) : shared_pinned_limit_;
  auto& eff_wave_store = EffectiveFileExpertStore();
  const bool eff_wave_bounded_cache = EffectiveHasBoundedHostCache();
  const bool int_bank_uses_cache =
      (int4_bank_mode_ || int3_bank_mode_ || int2_bank_mode_) && eff_wave_bounded_cache;
  // FP4 banks read from pageable mappings stage each wave through pinned buffers so H2D copies run at DMA speed.
  static const bool fp4_pinned_stage_enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_FP4_PINNED_STAGE", 1) == 1;
  const bool fp4_stage_eligible = nvfp4_mode_ && !int4_bank_mode_ && !int3_bank_mode_ && !int2_bank_mode_ &&
                                  !expert_blocks_ && !eff_wave_bounded_cache && nvfp4_fc1_b_ == nullptr &&
                                  fp4_pinned_stage_enabled;
  size_t pinned_avail = effective_pinned_limit;
  if (streaming && session_controller_ && session_controller_->PinnedBudget()) {
    const auto stats = session_controller_->PinnedBudget()->GetStats();
    const size_t ring_held = stream_shared_ ? stream_shared_->pinned_bytes : 0;
    const size_t used_total = SafeInt<size_t>(stats.committed) + stats.pending;
    const size_t other_used = used_total > ring_held ? used_total - ring_held : 0;
    const size_t bounce_held =
        session_controller_ ? SessionPromotionBudget::Instance().HeldBytes(session_controller_.get()) : 0;
    const size_t decode_held = other_used > bounce_held ? other_used - bounce_held : 0;
    // Keep decode headroom without consuming all of an explicitly small pinned budget.
    const bool reserve_decode = v4_planned_mode_ &&
                                v4_policy_.cpu_execution != onnxruntime::moe_offload::CpuExecutionMode::kDisabled;
    const size_t reserve_target = reserve_decode ? std::min(size_t{24} << 20, stats.limit / 2) : 0;
    const size_t reserved = bounce_held + std::max(decode_held, reserve_target);
    pinned_avail = std::min(pinned_avail, stats.limit > reserved ? stats.limit - reserved : 0);
  }

  size_t gpu_bytes = 0;
  int route_slots = 0;
  size_t route_bytes = 0;
  int wave_route_slots = 0;
  bool stream_no_cpu_tail = false;
  int eff_min_rows_cap = 1;
  int cpu_row_cap = 0;
  size_t contribution_bytes = 0;
  size_t cpu_row_bytes = 0;
  size_t resident_row_bytes = 0;
  size_t nvfp4_inter_bytes = 0;
  size_t stream_meta_bytes = 0;
  size_t scale_offset = 0;
  size_t index_offset = 0;
  size_t unit_offset = 0;
  size_t identity_offset = 0;
  size_t contribution_offset = 0;
  size_t bias_offset = 0;
  size_t hit_ids_offset = 0;
  size_t hit_compact_offset = 0;
  size_t cpu_ids_offset = 0;
  size_t permutation_offset = 0;
  size_t gathered_offset = 0;
  size_t wave_output_offset = 0;
  size_t nvfp4_inter_offset = 0;
  size_t cpu_rows_offset = 0;
  size_t workspace_offset = 0;
  size_t workspace_bytes = 0;
  size_t stream_ids_offset = 0;
  size_t stream_compact_offset = 0;
  size_t int3_grouped_ws_bytes = 0;
  size_t int3_grouped_ws_offset = 0;

  size_t host_bytes = 0;
  size_t landing_bytes = 0;
  int stream_waves_max = 0;
  bool use_int4_runner = false;
  bool use_relu2_dense = false;
  int relu2_dense_capacity = 0;
  size_t relu2_dense_perm_offset = 0;
  size_t relu2_dense_ids_offset = 0;
  size_t relu2_dense_ws_offset = 0;
  size_t relu2_dense_w_offset = 0;
  size_t wave_stage_offset = 0;
  int stage_weight_banks = 0;
  bool stage_weights_pinned = false;
  size_t host_index_offset = 0;
  size_t host_phase_offset = 0;
  size_t host_input_offset = 0;
  size_t host_result_offset = 0;
  size_t host_hit_ids_offset = 0;
  size_t host_hit_compact_offset = 0;
  size_t host_cpu_ids_offset = 0;
  size_t host_stream_ids_offset = 0;
  size_t host_stream_compact_offset = 0;

  while (true) {
    landing_bytes = 0;
    if (streaming) {
      for (auto& offsets : wave_bank_offsets) {
        for (size_t bank = 0; bank < offsets.size(); ++bank) {
          offsets[bank] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[bank]) * wave_experts, landing_bytes);
        }
      }
    }
    const size_t held_landing_bytes = streaming ? std::max(landing_bytes, stream_shared_->landing_bytes) : 0;
    stream_waves_max = streaming ? (num_experts_ + wave_experts - 1) / wave_experts : 0;
    const bool int4_runner_eligible = int4_bank_mode_ && runner_ != nullptr && tile_limit * k_ >= 256 &&
                                      ((resident && tile_limit * k_ / 8 >= eff_physical_slots) ||
                                       (streaming && tile_limit * k_ / 8 >= wave_experts));
    route_cap = SafeInt<int>(tile_limit) * static_cast<int>(k_);
    gpu_bytes = 0;
    route_slots = std::max(route_cap, kGroupedMoeMinRows);
    route_bytes = SafeInt<size_t>(route_slots) * sizeof(int);
    wave_route_slots = nvfp4_mode_ ? std::min(route_slots, 4096) : route_slots;
    stream_no_cpu_tail = streaming && (stream_min_rows_ <= 1 || tile_limit >= 2000);
    eff_min_rows_cap = stream_no_cpu_tail ? 1 : stream_min_rows_;
    cpu_row_cap = streaming ? std::min(route_cap, (eff_min_rows_cap - 1) * num_experts_) : route_cap;
    contribution_bytes = SafeInt<size_t>(route_cap) * hidden_size_ * elem_size;
    cpu_row_bytes = SafeInt<size_t>(std::max(cpu_row_cap, 1)) * hidden_size_ * elem_size;
    resident_row_bytes = SafeInt<size_t>(wave_route_slots) * hidden_size_ * elem_size;
    nvfp4_inter_bytes = nvfp4_mode_ ? static_cast<size_t>(SafeInt<size_t>(wave_route_slots) * inter_size_ * elem_size) : size_t{0};
    stream_meta_bytes = streaming
                            ? static_cast<size_t>(SafeInt<size_t>(route_slots + stream_waves_max * kGroupedMoeMinRows) * sizeof(int))
                            : size_t{0};

    scale_offset = AddSlab(route_bytes, gpu_bytes);
    index_offset = AddSlab(route_bytes, gpu_bytes);
    unit_offset = AddSlab(route_bytes, gpu_bytes);
    identity_offset = AddSlab(route_bytes, gpu_bytes);
    contribution_offset = AddSlab(contribution_bytes, gpu_bytes);
    bias_offset = has_bias ? AddSlab(contribution_bytes, gpu_bytes) : 0;
    hit_ids_offset = resident ? AddSlab(route_bytes, gpu_bytes) : 0;
    hit_compact_offset = resident ? AddSlab(route_bytes, gpu_bytes) : 0;
    cpu_ids_offset = (!stream_no_cpu_tail && (resident || streaming)) ? AddSlab(route_bytes, gpu_bytes) : 0;
    permutation_offset =
        ((resident || streaming) && (!nvfp4_mode_ || int4_runner_eligible))
            ? AddSlab(SafeInt<size_t>(wave_route_slots) * sizeof(int), gpu_bytes)
            : 0;
    gathered_offset = (resident || streaming) ? AddSlab(resident_row_bytes, gpu_bytes) : 0;
    wave_output_offset = (resident || streaming) ? AddSlab(resident_row_bytes, gpu_bytes) : 0;
    nvfp4_inter_offset = (nvfp4_mode_ && (resident || streaming)) ? AddSlab(nvfp4_inter_bytes, gpu_bytes) : 0;
    cpu_rows_offset = (!stream_no_cpu_tail && (resident || streaming)) ? AddSlab(streaming ? cpu_row_bytes : contribution_bytes, gpu_bytes) : 0;
    stream_ids_offset = streaming ? AddSlab(stream_meta_bytes, gpu_bytes) : 0;
    stream_compact_offset = streaming ? AddSlab(stream_meta_bytes, gpu_bytes) : 0;
    int3_grouped_ws_bytes =
        (int3_bank_mode_ && (resident || streaming))
            ? static_cast<size_t>(SafeInt<size_t>(route_slots * 4 + 16) * sizeof(int))
            : size_t{0};
    int3_grouped_ws_offset = int3_grouped_ws_bytes > 0 ? AddSlab(int3_grouped_ws_bytes, gpu_bytes) : 0;
    workspace_bytes = 0;
    use_int4_runner = false;
    if (int4_runner_eligible && (resident || streaming)) {
      const ck::MOEParallelismConfig parallelism;
      for (int capacity = wave_route_slots; capacity >= 256; capacity /= 2) {
        const int resident_experts = resident && capacity / 8 >= eff_physical_slots ? eff_physical_slots : 0;
        const int stream_experts = streaming && capacity / 8 >= wave_experts ? wave_experts : 0;
        if (resident_experts == 0 && stream_experts == 0) break;
        const int workspace_experts = std::max({resident ? eff_physical_slots : 0, streaming ? wave_experts : 0, 1});
        // The INT4 invocation passes weight scales only, so runMoe resolves use_awq=false; plan the same.
        const size_t candidate_bytes = runner_->getWorkspaceSize(
            capacity, hidden_size_, inter_size_, workspace_experts, 1,
            activation_type_, parallelism, /*use_awq=*/false, swiglu_fusion_);
        // Leave the GEMV buffers intact so an ineligible or over-budget wave can use the fallback.
        size_t required_bytes = gpu_bytes;
        AddSlab(candidate_bytes, required_bytes);
        if (held_landing_bytes <= effective_gpu_limit && required_bytes <= effective_gpu_limit - held_landing_bytes) {
          wave_route_slots = capacity;
          workspace_bytes = candidate_bytes;
          use_int4_runner = true;
          break;
        }
      }
    } else if (!nvfp4_mode_ && (resident || streaming)) {
      workspace_bytes = streaming ? stream_workspace_bytes_ : resident_workspace_bytes_;
    }
    workspace_offset = workspace_bytes > 0 ? AddSlab(workspace_bytes, gpu_bytes) : 0;
    use_relu2_dense = false;
    relu2_dense_capacity = 0;
    if (relu2_dense_runner_ && (resident || streaming) && wave_route_slots >= relu2_dense_min_routes_) {
      // The dense path dequantizes one slot group at a time, so its scratch is bounded by the group, not the wave.
      const int group = relu2_dense_group_;
      const ck::MOEParallelismConfig parallelism;
      const size_t dense_ws = relu2_dense_runner_->getWorkspaceSize(
          wave_route_slots, hidden_size_, inter_size_, group, 1, activation_type_, parallelism,
          /*use_awq=*/false, swiglu_fusion_);
      const size_t dense_weights = SafeInt<size_t>(group) * 2 * inter_size_ * hidden_size_ * elem_size;
      size_t required_bytes = gpu_bytes;
      const size_t perm_off = AddSlab(SafeInt<size_t>(wave_route_slots) * sizeof(int), required_bytes);
      const size_t ids_off = AddSlab(SafeInt<size_t>(wave_route_slots) * sizeof(int), required_bytes);
      const size_t ws_off = AddSlab(dense_ws, required_bytes);
      const size_t w_off = AddSlab(dense_weights, required_bytes);
      if (held_landing_bytes <= effective_gpu_limit && required_bytes <= effective_gpu_limit - held_landing_bytes) {
        gpu_bytes = required_bytes;
        use_relu2_dense = true;
        relu2_dense_capacity = wave_route_slots;
        relu2_dense_perm_offset = perm_off;
        relu2_dense_ids_offset = ids_off;
        relu2_dense_ws_offset = ws_off;
        relu2_dense_w_offset = w_off;
      } else if (tile_limit >= 2048) {
        // Without the dense scratch every wave would run the FP4 GEMV, which is many times slower on prefill-sized
        // waves than streaming the cold experts once more per call: halve the tile, whose buffers scale with it.
        tile_limit /= 2;
        continue;
      }
    }

    host_bytes = 0;
    host_index_offset = AddSlab(route_bytes, host_bytes);
    host_phase_offset = AddSlab(tile_limit, host_bytes);
    host_input_offset = stream_no_cpu_tail ? 0 : AddSlab(SafeInt<size_t>(tile_limit) * hidden_size_ * elem_size, host_bytes);
    host_result_offset = stream_no_cpu_tail ? 0 : AddSlab(streaming ? cpu_row_bytes : contribution_bytes, host_bytes);
    host_hit_ids_offset = resident ? AddSlab(route_bytes, host_bytes) : 0;
    host_hit_compact_offset = resident ? AddSlab(route_bytes, host_bytes) : 0;
    host_cpu_ids_offset = (!stream_no_cpu_tail && (resident || streaming)) ? AddSlab(route_bytes, host_bytes) : 0;
    host_stream_ids_offset = streaming ? AddSlab(stream_meta_bytes, host_bytes) : 0;
    host_stream_compact_offset = streaming ? AddSlab(stream_meta_bytes, host_bytes) : 0;
    const size_t one_wave_w_bytes =
        SafeInt<size_t>(wave_experts) * (resident_bank_bytes_[0] + resident_bank_bytes_[1]);
    const size_t one_wave_s_bytes =
        SafeInt<size_t>(wave_experts) * (resident_bank_bytes_[2] + resident_bank_bytes_[3]);
    const size_t one_wave_g_bytes =
        fp4_stage_eligible
            ? static_cast<size_t>(SafeInt<size_t>(wave_experts) * (resident_bank_bytes_[4] + resident_bank_bytes_[5]))
            : size_t{0};
    const size_t base_host_bytes = host_bytes;
    const size_t mandatory_stage_bytes = streaming && (int4_bank_mode_ || int2_bank_mode_) ? 2 * one_wave_s_bytes : 0;
    if (mandatory_stage_bytes > 0) AddSlab(mandatory_stage_bytes, host_bytes);
    const bool gpu_fits = held_landing_bytes <= effective_gpu_limit && gpu_bytes <= effective_gpu_limit - held_landing_bytes;
    if (gpu_fits && host_bytes <= pinned_avail) {
      host_bytes = base_host_bytes;
      const size_t base_host_aligned = (SafeInt<size_t>(host_bytes) + 255) / 256 * 256;
      stage_weight_banks = 0;
      if (streaming && (int4_bank_mode_ || int2_bank_mode_ || (int3_bank_mode_ && !expert_blocks_) || fp4_stage_eligible) &&
          !int_bank_uses_cache && !all_expert_banks_registered_) {
        // Pinned FP4 staging also holds the double-buffered per-expert global scales (zero for other modes).
        if (base_host_aligned + 2 * (one_wave_w_bytes + one_wave_s_bytes + one_wave_g_bytes) <= pinned_avail) {
          stage_weight_banks = 2;
        } else if (wave_experts > 16 &&
                   base_host_aligned + 2 * ((one_wave_w_bytes + 1) / 2 + (one_wave_s_bytes + 1) / 2 +
                                            (one_wave_g_bytes + 1) / 2) <=
                       pinned_avail) {
          wave_experts = std::max(1, wave_experts / 2);
          continue;
        } else if (base_host_aligned + one_wave_w_bytes + 2 * one_wave_s_bytes + 2 * one_wave_g_bytes <= pinned_avail) {
          stage_weight_banks = 1;
        }
      }
      stage_weights_pinned = stage_weight_banks > 0;
      const size_t stage_bytes = mandatory_stage_bytes +
                                 static_cast<size_t>(stage_weight_banks) * one_wave_w_bytes +
                                 ((int3_bank_mode_ || fp4_stage_eligible) && stage_weights_pinned ? 2 * one_wave_s_bytes : 0) +
                                 (fp4_stage_eligible && stage_weights_pinned ? 2 * one_wave_g_bytes : 0);
      wave_stage_offset = stage_bytes > 0 ? AddSlab(stage_bytes, host_bytes) : 0;
      break;
    }
    if (streaming && wave_experts > 1 &&
        ((!gpu_fits && landing_bytes >= effective_gpu_limit / 2) ||
         (base_host_bytes <= pinned_avail && mandatory_stage_bytes > 0 && host_bytes > pinned_avail))) {
      wave_experts = std::max(1, wave_experts / 2);
    } else if (tile_limit > 1 && (!streaming || !int4_bank_mode_ || shrink_stream_tile_)) {
      tile_limit = std::max(1, tile_limit / 2);
    } else if (streaming && wave_experts > 1) {
      wave_experts = std::max(1, wave_experts / 2);
    } else {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload shared scratch exceeds configured GPU or pinned limits.");
    }
  }

  if (streaming && resident_log_) {
    std::fprintf(stderr,
                 "QMoEOffload staging layer=%lld weight_banks=%d pinned_bytes=%zu tile=%d "
                 "scratch_bytes=%zu\n",
                 static_cast<long long>(layer_index_), stage_weight_banks, host_bytes, tile_limit, gpu_bytes);
  }
  auto scratch = GetScratchBuffer<uint8_t>(gpu_bytes, GetComputeStream(context));
  auto completed = std::make_shared<bool>(false);
  IAllocatorUniquePtr<uint8_t> pinned;
  uint8_t* pinned_base = nullptr;
  if (streaming) {
    int dev_id = 0;
    static_cast<void>(cudaGetDevice(&dev_id));
    auto ensure_st = stream_shared_->Ensure(dev_id, landing_bytes, host_bytes, static_cast<size_t>(stream_waves_max));
    if (!ensure_st.IsOK()) {
      SessionPromotionBudget::Instance().ReleaseIdleBounce(session_controller_.get());
      ReleasePersistentDecodePinned();
      ensure_st = stream_shared_->Ensure(dev_id, landing_bytes, host_bytes, static_cast<size_t>(stream_waves_max));
    }
    ORT_RETURN_IF_ERROR(ensure_st);
    pinned_base = stream_shared_->pinned;
  } else {
    const bool reuse_pinned =
        (session_controller_ != nullptr) ||
        (ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_PINNED_REUSE", 0) == 1);
    if (reuse_pinned) {
      try {
        pinned = AllocateReusableQMoEPinnedBuffer(host_bytes, shared_pinned_limit_, completed);
      } catch (const std::exception&) {
        if (aux_stream_) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(aux_stream_));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        SessionPromotionBudget::Instance().ReleaseIdleBounce(session_controller_.get());
        ReleasePersistentDecodePinned();
        pinned = AllocateReusableQMoEPinnedBuffer(host_bytes, shared_pinned_limit_, completed);
      }
    } else {
      pinned = AllocateBufferOnCPUPinned<uint8_t>(host_bytes);
    }
    pinned_base = pinned.get();
  }
  ORT_RETURN_IF_NOT(scratch && pinned_base, "QMoEOffload cannot allocate bounded shared scratch.");

  bool failed = false;
  StreamDrain drain(stream, failed, completed);
  auto* base = scratch.get();
  auto* scales = reinterpret_cast<float*>(base + scale_offset);
  auto* indices = reinterpret_cast<int*>(base + index_offset);
  auto* unit_scales = reinterpret_cast<float*>(base + unit_offset);
  auto* identity = reinterpret_cast<int*>(base + identity_offset);
  auto* contributions = base + contribution_offset;
  auto* route_bias = has_bias ? (base + bias_offset) : nullptr;
  auto* host_indices = reinterpret_cast<int*>(pinned_base + host_index_offset);
  auto* host_phases = reinterpret_cast<int8_t*>(pinned_base + host_phase_offset);
  auto* host_input = pinned_base + host_input_offset;
  auto* host_result = pinned_base + host_result_offset;
  auto* host_hit_ids = reinterpret_cast<int*>(pinned_base + host_hit_ids_offset);
  auto* host_hit_compact = reinterpret_cast<int*>(pinned_base + host_hit_compact_offset);
  auto* host_cpu_ids = reinterpret_cast<int*>(pinned_base + host_cpu_ids_offset);
  auto* host_stream_ids = reinterpret_cast<int*>(pinned_base + host_stream_ids_offset);
  auto* host_stream_compact = reinterpret_cast<int*>(pinned_base + host_stream_compact_offset);
  auto* stream_ids = reinterpret_cast<int*>(base + stream_ids_offset);
  auto* stream_compact = reinterpret_cast<int*>(base + stream_compact_offset);
  auto* hit_ids = reinterpret_cast<int*>(base + hit_ids_offset);
  auto* hit_compact = reinterpret_cast<int*>(base + hit_compact_offset);
  auto* cpu_ids = reinterpret_cast<int*>(base + cpu_ids_offset);
  auto* permutation = reinterpret_cast<int*>(base + permutation_offset);
  auto* gathered = base + gathered_offset;
  auto* wave_output = base + wave_output_offset;
  auto* nvfp4_inter_buf = base + nvfp4_inter_offset;
  auto* cpu_rows = base + cpu_rows_offset;
  auto* workspace = reinterpret_cast<char*>(base + workspace_offset);
  auto* int3_grouped_ws = int3_grouped_ws_bytes > 0 ? reinterpret_cast<int*>(base + int3_grouped_ws_offset) : nullptr;
  auto* relu2_dense_perm = use_relu2_dense ? reinterpret_cast<int*>(base + relu2_dense_perm_offset) : nullptr;
  auto* relu2_dense_ids = use_relu2_dense ? reinterpret_cast<int*>(base + relu2_dense_ids_offset) : nullptr;
  auto* relu2_dense_ws = use_relu2_dense ? reinterpret_cast<char*>(base + relu2_dense_ws_offset) : nullptr;
  auto* relu2_dense_w = use_relu2_dense ? base + relu2_dense_w_offset : nullptr;

  const ck::ActivationParams runner_activation = BuildRunnerActivationParams(
      activation_type_, activation_alpha_, activation_beta_, swiglu_limit_, swiglu_fusion_, is_situ_);
  uint8_t* slab = borrowed_cache ? borrowed_cache->slab_ptr : (resident ? resident_slab_.get() : nullptr);
  const auto quantization = (!nvfp4_mode_ && resident)
                                ? ck::QuantParams::GroupWise(32, slab + eff_bank_offsets[2], slab + eff_bank_offsets[3])
                                : ck::QuantParams{};
  struct HitRoute {
    int slot;
    int route;
  };
  InlinedVector<HitRoute> hits;
  const ck::MOEParallelismConfig parallelism;
  const int group_calls = std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_GROUPED_CALLS", group_calls_), 1, 64);
  CpuWork cpu_work(group_calls, num_experts_, hidden_size_, inter_size_);
  auto& expert_routes = cpu_work.expert_routes;
  InlinedVector<char> stream_skip;
  InlinedVector<int> stream_list;

  std::array<int, 5> obs_phase_rows{};
  std::array<std::vector<int>, 5> obs_phase_expert_rows{};

  const void* bias_gpu_ptr = fc2_bias_gpu_ ? fc2_bias_gpu_.get()
                                           : (bias && bias->Location().device.Type() == OrtDevice::GPU ? bias->DataRaw() : nullptr);
  IAllocatorUniquePtr<uint8_t> transient_bias_gpu;
  if (!bias_gpu_ptr && bias && bias->Location().device.Type() == OrtDevice::CPU) {
    transient_bias_gpu = GetScratchBuffer<uint8_t>(bias->SizeInBytes(), GetComputeStream(context));
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(transient_bias_gpu.get(), bias->DataRaw(), bias->SizeInBytes(),
                                         cudaMemcpyHostToDevice, stream));
    bias_gpu_ptr = transient_bias_gpu.get();
  }

  auto launch_nvfp4_gemv_pair = [&](const void* act_in, const uint8_t* w_base, const std::array<size_t, 6>& bank_offs,
                                    const void* fc1_bias_dev,
                                    const int* expert_map, const int* route_ids_dev,
                                    int num_exp, int num_r, void* out_buf,
                                    bool streamed, const int* host_expert_map) -> Status {
    const uint8_t* fc1_w = w_base + bank_offs[0];
    const uint8_t* fc2_w = w_base + bank_offs[1];
    const uint8_t* fc1_s = w_base + bank_offs[2];
    const uint8_t* fc2_s = w_base + bank_offs[3];
    if (int3_bank_mode_) {
      Int3MoeParams p{};
      p.tensor_core_min_routes = int3_tc_min_routes_;
      p.input = act_in;
      p.output = nullptr;
      p.activation = nvfp4_inter_buf;
      p.fc2_partial = out_buf;
      p.experts = expert_map;
      p.num_experts = num_exp;
      p.fc1 = {fc1_w, fc1_s, nullptr, fc1_bias_dev, 3};
      p.fc2 = {fc2_w, fc2_s, nullptr, bias_gpu_ptr, 3};
      p.rows = num_r;
      p.hidden = hidden_size_;
      p.intermediate = inter_size_;
      p.top_k = 1;
      p.block_size = int3_block_size_;
      p.alpha = activation_alpha_;
      p.beta = activation_beta_;
      p.limit = swiglu_limit_;
      p.is_bfloat16 = is_bf16_;
      p.source_route_ids = nullptr;
      p.fc2_bias_route_ids = route_ids_dev;
      p.fc2_bias_expert_indices = indices;
      p.input_is_gathered = true;
      p.total_routes_override = num_r;
      p.grouped_workspace =
          (!disable_int3_tc_prefill_ && num_r >= 32 && num_exp > 0 && num_exp <= 512) ? int3_grouped_ws : nullptr;
      bool used_grouped = false;
      bool used_tc = false;
      CUDA_RETURN_IF_ERROR(LaunchInt3Moe(p, stream, &used_grouped, &used_tc));
      if (resident_log_) {
        std::fprintf(stderr, "QMoEOffload INT3 prefill layer=%lld source=%s routes=%d grouped=%d tc=%d\n",
                     static_cast<long long>(layer_index_), streamed ? "streamed" : "resident", num_r,
                     used_grouped ? 1 : 0, used_tc ? 1 : 0);
      }
      return Status::OK();
    }
    if (int2_bank_mode_) {
      if (is_bf16_) {
        const int64_t* const sorted_expert_map_tag =
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(1));
        gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint2b_t>(
            static_cast<const __nv_bfloat16*>(act_in),
            reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
            reinterpret_cast<const __nv_bfloat16*>(fc1_s),
            static_cast<const __nv_bfloat16*>(fc1_bias_dev),
            reinterpret_cast<__nv_bfloat16*>(nvfp4_inter_buf),
            sorted_expert_map_tag, expert_map, num_exp, num_r, inter_size_, hidden_size_, int2_block_size_, sm_,
            runner_activation, nullptr, num_r, nullptr, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
            ,
            moe_tc_min_rows_
#endif
        );
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint2b_t>(
            reinterpret_cast<const __nv_bfloat16*>(nvfp4_inter_buf),
            reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
            reinterpret_cast<const __nv_bfloat16*>(fc2_s),
            nullptr,
            static_cast<__nv_bfloat16*>(out_buf),
            sorted_expert_map_tag, expert_map, num_exp, num_r, hidden_size_, inter_size_, int2_block_size_, sm_, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
            ,
            moe_tc_min_rows_
#endif
        );
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
      } else {
        gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint2b_t>(
            static_cast<const half*>(act_in),
            reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
            reinterpret_cast<const half*>(fc1_s),
            static_cast<const half*>(fc1_bias_dev),
            reinterpret_cast<half*>(nvfp4_inter_buf),
            nullptr, expert_map, num_exp, num_r, inter_size_, hidden_size_, int2_block_size_, sm_,
            runner_activation, nullptr, num_r, nullptr, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
            ,
            moe_tc_min_rows_
#endif
        );
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint2b_t>(
            reinterpret_cast<const half*>(nvfp4_inter_buf),
            reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
            reinterpret_cast<const half*>(fc2_s),
            nullptr,
            static_cast<half*>(out_buf),
            nullptr, expert_map, num_exp, num_r, hidden_size_, inter_size_, int2_block_size_, sm_, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
            ,
            moe_tc_min_rows_
#endif
        );
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
      }
      return Status::OK();
    }
    if (int4_bank_mode_) {
      if (use_int4_runner && num_r >= 64 && num_r >= num_exp * 4 && num_r <= wave_route_slots) {
        const auto int4_quant = is_bf16_
                                    ? ck::QuantParams::GroupWise(32, reinterpret_cast<const __nv_bfloat16*>(fc1_s),
                                                                 reinterpret_cast<const __nv_bfloat16*>(fc2_s))
                                    : ck::QuantParams::GroupWise(32, reinterpret_cast<const half*>(fc1_s),
                                                                 reinterpret_cast<const half*>(fc2_s));
        if (resident_log_) {
          std::fprintf(stderr, "QMoEOffload INT4 CUTLASS layer=%lld routes=%d capacity=%d workspace_bytes=%zu\n",
                       static_cast<long long>(layer_index_), num_r, wave_route_slots, workspace_bytes);
        }
        runner_->runMoe(act_in, nullptr, expert_map, unit_scales,
                        fc1_w, fc1_bias_dev, activation_type_,
                        fc2_w, nullptr, int4_quant, num_r, hidden_size_, inter_size_,
                        num_exp, 1, workspace, out_buf, permutation, parallelism,
                        runner_activation, {}, stream);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        return Status::OK();
      }
      if (is_bf16_) {
        const bool fc1_tc = gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint4b_t>(
            static_cast<const __nv_bfloat16*>(act_in),
            reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
            reinterpret_cast<const __nv_bfloat16*>(fc1_s),
            static_cast<const __nv_bfloat16*>(fc1_bias_dev),
            reinterpret_cast<__nv_bfloat16*>(nvfp4_inter_buf),
            nullptr, expert_map, num_exp, num_r, inter_size_, hidden_size_, 32, sm_,
            runner_activation, nullptr, num_r, nullptr, stream,
            moe_tc_min_rows_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        const bool fc2_tc = gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint4b_t>(
            reinterpret_cast<const __nv_bfloat16*>(nvfp4_inter_buf),
            reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
            reinterpret_cast<const __nv_bfloat16*>(fc2_s),
            nullptr,
            static_cast<__nv_bfloat16*>(out_buf),
            nullptr, expert_map, num_exp, num_r, hidden_size_, inter_size_, 32, sm_, stream,
            moe_tc_min_rows_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (resident_log_ && fc1_tc && fc2_tc) {
          std::fprintf(stderr, "QMoEOffload INT4 TC prefill layer=%lld source=%s routes=%d\n",
                       static_cast<long long>(layer_index_), streamed ? "streamed" : "resident", num_r);
        }
      } else {
        gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint4b_t>(
            static_cast<const half*>(act_in),
            reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
            reinterpret_cast<const half*>(fc1_s),
            static_cast<const half*>(fc1_bias_dev),
            reinterpret_cast<half*>(nvfp4_inter_buf),
            nullptr, expert_map, num_exp, num_r, inter_size_, hidden_size_, 32, sm_,
            runner_activation, nullptr, num_r, nullptr, stream,
            moe_tc_min_rows_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint4b_t>(
            reinterpret_cast<const half*>(nvfp4_inter_buf),
            reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
            reinterpret_cast<const half*>(fc2_s),
            nullptr,
            static_cast<half*>(out_buf),
            nullptr, expert_map, num_exp, num_r, hidden_size_, inter_size_, 32, sm_, stream,
            moe_tc_min_rows_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
      }
      return Status::OK();
    }
    const float* fc1_g = reinterpret_cast<const float*>(w_base + bank_offs[4]);
    const float* fc2_g = reinterpret_cast<const float*>(w_base + bank_offs[5]);
    if (relu2_mode_) {
      const float clamp = std::isfinite(swiglu_limit_) && swiglu_limit_ > 0.0f ? swiglu_limit_ : 0.0f;
      const size_t row_bytes = SafeInt<size_t>(hidden_size_) * elem_size;
      auto run_gemv = [&](int r0, int count) -> Status {
        const void* act = static_cast<const uint8_t*>(act_in) + static_cast<size_t>(r0) * row_bytes;
        void* out = static_cast<uint8_t*>(out_buf) + static_cast<size_t>(r0) * row_bytes;
        return is_bf16_
                   ? LaunchMxfp4Relu2ExpertPair<__nv_bfloat16>(act, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g,
                                                               nvfp4_inter_buf, out, expert_map + r0, num_exp, count,
                                                               inter_size_, hidden_size_, sm_, clamp, stream)
                   : LaunchMxfp4Relu2ExpertPair<half>(act, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g,
                                                      nvfp4_inter_buf, out, expert_map + r0, num_exp, count,
                                                      inter_size_, hidden_size_, sm_, clamp, stream);
      };
      const bool dense_eligible =
          use_relu2_dense && host_expert_map != nullptr && num_r >= relu2_dense_min_routes_ &&
          num_r <= relu2_dense_capacity &&
          std::all_of(host_expert_map, host_expert_map + num_r, [&](int s) { return s >= 0 && s < num_exp; });
      if (!dense_eligible) return run_gemv(0, num_r);

      // Routes arrive grouped by ascending slot. Each run of routes whose slots fit in a window of relu2_dense_group_
      // slots is served by dequantizing that window to T and running the dense grouped GEMM (FC1 -> soft-clamped relu2
      // -> FC2); sparse windows keep the FP4 GEMV, which avoids the dequantization traffic.
      const int group = relu2_dense_group_;
      const size_t w_elems = SafeInt<size_t>(inter_size_) * hidden_size_;
      const size_t w_stride = w_elems / 2;
      const size_t s_stride = w_elems / 32;
      uint8_t* deq_fc1 = relu2_dense_w;
      uint8_t* deq_fc2 = relu2_dense_w + static_cast<size_t>(group) * w_elems * elem_size;
      int dense_routes = 0;
      int dense_groups = 0;
      int r0 = 0;
      while (r0 < num_r) {
        const int s0 = host_expert_map[r0];
        int s_last = s0;
        int r1 = r0 + 1;
        while (r1 < num_r && host_expert_map[r1] >= s0 && host_expert_map[r1] < s0 + group) {
          s_last = std::max(s_last, host_expert_map[r1]);
          ++r1;
        }
        const int span = s_last - s0 + 1;
        const int count = r1 - r0;
        if (count < 4 * span) {
          ORT_RETURN_IF_ERROR(run_gemv(r0, count));
          r0 = r1;
          continue;
        }
        if (is_bf16_) {
          LaunchQMoEDequantizeFp4Weights(fc1_w + s0 * w_stride, fc1_s + s0 * s_stride, fc1_g + s0,
                                         reinterpret_cast<__nv_bfloat16*>(deq_fc1), span, inter_size_, hidden_size_, stream);
          LaunchQMoEDequantizeFp4Weights(fc2_w + s0 * w_stride, fc2_s + s0 * s_stride, fc2_g + s0,
                                         reinterpret_cast<__nv_bfloat16*>(deq_fc2), span, hidden_size_, inter_size_, stream);
        } else {
          LaunchQMoEDequantizeFp4Weights(fc1_w + s0 * w_stride, fc1_s + s0 * s_stride, fc1_g + s0,
                                         reinterpret_cast<half*>(deq_fc1), span, inter_size_, hidden_size_, stream);
          LaunchQMoEDequantizeFp4Weights(fc2_w + s0 * w_stride, fc2_s + s0 * s_stride, fc2_g + s0,
                                         reinterpret_cast<half*>(deq_fc2), span, hidden_size_, inter_size_, stream);
        }
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadRebaseIds(expert_map + r0, relu2_dense_ids, count, s0, stream));
        relu2_dense_runner_->runMoe(static_cast<const uint8_t*>(act_in) + static_cast<size_t>(r0) * row_bytes, nullptr,
                                    relu2_dense_ids, unit_scales, deq_fc1, nullptr, activation_type_, deq_fc2, nullptr,
                                    ck::QuantParams{}, count, hidden_size_, inter_size_, span, 1, relu2_dense_ws,
                                    static_cast<uint8_t*>(out_buf) + static_cast<size_t>(r0) * row_bytes, relu2_dense_perm,
                                    parallelism, runner_activation, {}, stream);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        dense_routes += count;
        ++dense_groups;
        r0 = r1;
      }
      if (resident_log_) {
        std::fprintf(stderr, "QMoEOffload MXFP4 relu2 dense layer=%lld source=%s routes=%d dense_routes=%d groups=%d\n",
                     static_cast<long long>(layer_index_), streamed ? "streamed" : "resident", num_r, dense_routes,
                     dense_groups);
      }
      return Status::OK();
    }
    const int fp4_group = mxfp4_mode_ ? 32 : 16;
    if (is_bf16_) {
      gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<__nv_bfloat16>(
          static_cast<const __nv_bfloat16*>(act_in), fc1_w,
          nullptr, fc1_s, fc1_g, static_cast<const __nv_bfloat16*>(fc1_bias_dev),
          reinterpret_cast<__nv_bfloat16*>(nvfp4_inter_buf), nullptr, expert_map, num_exp,
          num_r, inter_size_, hidden_size_, fp4_group, sm_, runner_activation, gemv::MoeGemvConfig::kDefault,
          false, true, nullptr, num_r, stream, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_fp4_symmetric<__nv_bfloat16>(
          reinterpret_cast<const __nv_bfloat16*>(nvfp4_inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
          static_cast<__nv_bfloat16*>(out_buf), nullptr, expert_map, num_exp,
          num_r, hidden_size_, inter_size_, fp4_group, sm_, gemv::MoeGemvConfig::kDefault,
          false, true, stream, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else {
      gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<half>(
          static_cast<const half*>(act_in), fc1_w,
          nullptr, fc1_s, fc1_g, static_cast<const half*>(fc1_bias_dev),
          reinterpret_cast<half*>(nvfp4_inter_buf), nullptr, expert_map, num_exp,
          num_r, inter_size_, hidden_size_, fp4_group, sm_, runner_activation, gemv::MoeGemvConfig::kDefault,
          false, true, nullptr, num_r, stream, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      gemv::launch_moe_gemv_fp4_symmetric<half>(
          reinterpret_cast<const half*>(nvfp4_inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
          static_cast<half*>(out_buf), nullptr, expert_map, num_exp,
          num_r, hidden_size_, inter_size_, fp4_group, sm_, gemv::MoeGemvConfig::kDefault,
          false, true, stream, true, false);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return Status::OK();
  };

  std::vector<StagedRouteObservation> staged_sync_routes;
  const bool stage_obs_until_run_end = (session_controller_ != nullptr);
  // A warm-up run (ep.cuda.qmoe_in_warmup) must not feed scores, route statistics or promotions, like the async path.
  // The flag is sampled once so that every tile of this invocation agrees.
  const bool in_warmup = IsInQMoEWarmup(session_controller_.get());
  if (stage_obs_until_run_end && resident_slots_ > 0 && !in_warmup) {
    staged_sync_routes = TakeStagedRouteBuffer();
    staged_sync_routes.reserve(SafeInt<size_t>(rows) * k_);
  }
  if (in_warmup && num_experts_ >= 64) {
    MarkQMoEWarmupTouchedHostPages(session_controller_.get());
  } else if (!in_warmup && layer_index_ == 0) {
    MaybeTrimPostWarmupWorkingSet(session_controller_.get());
  }

  const Tensor* router_bias_opt = (routing_type_ == 1) ? context->Input<Tensor>(14) : nullptr;
  // Cross-layer prestaging: the waves of this call DMA from the job the previous layer posted for this node. Only
  // calls of at least la_min_rows rows post jobs: smaller prefills route few of the cold experts, and their jobs would
  // hold the CPU pool into the decode steps after them.
  const int la_min_rows = StreamLookaheadMinRows();
  const bool la_post = stream_lookahead_ && streaming && fp4_stage_eligible && !in_warmup && rows >= la_min_rows &&
                       HasStreamLookaheadSuccessor();
  const bool la_active = stream_lookahead_ && streaming && fp4_stage_eligible && stream_lookahead_->IsOwner(this);
  if (stream_lookahead_ && !la_active) stream_lookahead_->Cancel(this);
  int la_waves = 0;
  int la_direct_waves = 0;
  int la_total_waves = 0;
  uint64_t la_wait_ns = 0;
  InlinedVector<int> la_slots;
  InlinedVector<int> route_counts;
  InlinedVector<int> last_token;
  for (int64_t start = 0; start < rows;) {
    const int tile_rows = static_cast<int>(std::min<int64_t>(tile_limit, rows - start));
    const int routes = SafeInt<int>(tile_rows) * k_;
    const size_t activation_start = SafeInt<size_t>(start) * hidden_size_;
    const size_t tile_act_bytes = SafeInt<size_t>(tile_rows) * hidden_size_ * elem_size;

    const bool use_peer_prefill =
        nvfp4_mode_ && !peer_devices_.empty() && peer_resident_slots_ > 0 &&
        streaming && tile_rows >= 32 &&
        !(host_cache_bytes_ > 0 && file_expert_store_.IsInitialized()) &&
        !expert_blocks_ && nvfp4_fc1_w_ && nvfp4_fc2_w_ && nvfp4_fc1_s_ && nvfp4_fc2_s_ &&
        nvfp4_fc1_b_ == nullptr;
    const size_t n_prefill_peers = use_peer_prefill ? peer_devices_.size() : 0;
    std::array<QMoESharedPeerPrefillEngine*, onnxruntime::moe_offload::kMaxPeerMoeDevices> peer_engs{};
    std::array<std::unique_lock<std::mutex>, onnxruntime::moe_offload::kMaxPeerMoeDevices> peer_eng_lks{};
    if (use_peer_prefill) {
      const size_t p_route_slots = static_cast<size_t>(std::max(routes, kGroupedMoeMinRows));
      const size_t p_meta_ints = p_route_slots + static_cast<size_t>(stream_waves_max) * kGroupedMoeMinRows;
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        const auto& prt = peer_devices_[p];
        peer_engs[p] = &QMoESharedPeerPrefillEngine::ForDevices(device_id_, prt.device_id);
        peer_eng_lks[p] = std::unique_lock<std::mutex>(peer_engs[p]->api_mu);
        size_t p_scratch_bytes = 0;
        static_cast<void>(AddSlab(p_route_slots * sizeof(float), p_scratch_bytes));
        static_cast<void>(AddSlab(p_route_slots * sizeof(int), p_scratch_bytes));
        static_cast<void>(AddSlab(p_route_slots * sizeof(int), p_scratch_bytes));
        static_cast<void>(AddSlab(p_route_slots * sizeof(int), p_scratch_bytes));
        static_cast<void>(AddSlab(p_route_slots * sizeof(int), p_scratch_bytes));
        static_cast<void>(AddSlab(p_meta_ints * sizeof(int), p_scratch_bytes));
        static_cast<void>(AddSlab(p_meta_ints * sizeof(int), p_scratch_bytes));
        static_cast<void>(AddSlab(SafeInt<size_t>(routes) * hidden_size_ * elem_size, p_scratch_bytes));
        if (!int3_bank_mode_ && prt.fc2_bias_gpu != nullptr) {
          static_cast<void>(AddSlab(SafeInt<size_t>(routes) * hidden_size_ * elem_size, p_scratch_bytes));
        }
        static_cast<void>(AddSlab(p_route_slots * hidden_size_ * elem_size, p_scratch_bytes));
        static_cast<void>(AddSlab(p_route_slots * hidden_size_ * elem_size, p_scratch_bytes));
        static_cast<void>(AddSlab(p_route_slots * inter_size_ * elem_size, p_scratch_bytes));
        if (int3_bank_mode_) {
          static_cast<void>(AddSlab((p_route_slots * 4 + 16) * sizeof(int), p_scratch_bytes));
        }
        ORT_RETURN_IF_ERROR(peer_engs[p]->EnsureCapacity(
            device_id_, prt.device_id, tile_act_bytes, static_cast<size_t>(routes), p_meta_ints, p_scratch_bytes));
      }
    }

    LaunchOffloadRouterTopK(router, router_bias_opt, static_cast<size_t>(start), tile_rows, scales, indices,
                            min_expert_weight_, stream);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_indices, indices, SafeInt<size_t>(routes) * sizeof(int), cudaMemcpyDeviceToHost, stream));
    if (use_peer_prefill && peer_engs[0] != nullptr) {
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
          peer_engs[0]->h_primary_scales, scales, SafeInt<size_t>(routes) * sizeof(float), cudaMemcpyDeviceToHost, stream));
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            peer_engs[p]->h_tile_in, static_cast<const uint8_t*>(input->DataRaw()) + activation_start * elem_size,
            tile_act_bytes, cudaMemcpyDeviceToHost, stream));
      }
    }
    if (phase) {
      if (phase->Location().device.Type() == OrtDevice::GPU) {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_phases, phase->Data<int8_t>() + start, tile_rows, cudaMemcpyDeviceToHost, stream));
      } else {
        std::memcpy(host_phases, phase->Data<int8_t>() + start, tile_rows);
      }
    } else {
      const int8_t inferred_phase = (rows > async_max_tokens_) ? 0 : 1;
      std::fill_n(host_phases, tile_rows, inferred_phase);
    }
    const bool tile_no_cpu_tail =
        stream_no_cpu_tail ||
        (streaming && (stream_min_rows_ <= 1 || tile_rows >= 2000 || (in_warmup && tile_rows >= 128)));
    if (!tile_no_cpu_tail) {
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_input, static_cast<const uint8_t*>(input->DataRaw()) + activation_start * elem_size,
                                           SafeInt<size_t>(tile_rows) * hidden_size_ * elem_size, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_RETURN_IF_ERROR(drain.Synchronize());
    // Routing is host work on the critical path: hold the prestaging worker between its batches until it is done.
    if (stream_lookahead_) stream_lookahead_->SetPaused(true);
    auto la_resume = gsl::finally([this] {
      if (stream_lookahead_) stream_lookahead_->SetPaused(false);
    });

    for (auto& assignments : expert_routes) assignments.clear();
    hits.clear();
    hits.reserve(static_cast<size_t>(routes));
    std::array<InlinedVector<HitRoute>, onnxruntime::moe_offload::kMaxPeerMoeDevices> peer_hits_by_dev{};
    uint64_t total_tile_peer_hits = 0;
    uint64_t active_tile_routes = 0;
    const int k = static_cast<int>(k_);
    // Each call starts with empty route lists; sizing the cold experts' lists up front avoids growing each of them
    // several times, route by route.
    route_counts.assign(static_cast<size_t>(num_experts_), 0);
    for (int route = 0; route < routes; ++route) {
      const int expert = host_indices[route];
      if (expert >= 0 && expert < num_experts_) ++route_counts[static_cast<size_t>(expert)];
    }
    for (int expert = 0; expert < num_experts_; ++expert) {
      const int expert_count = route_counts[static_cast<size_t>(expert)];
      if (expert_count > 0 && !(resident && eff_expert_slot[expert] >= 0)) {
        expert_routes[expert].reserve(static_cast<size_t>(expert_count));
      }
    }
    // The last token that routed each expert: a duplicate route is found without rescanning the token's routes.
    last_token.assign(static_cast<size_t>(num_experts_), -1);
    const bool record_routes = resident_slots_ > 0 && !in_warmup;
    for (int token = 0; token < tile_rows; ++token) {
      const int token_phase = host_phases[token];
      ORT_RETURN_IF(token_phase < 0 || token_phase >= 5, "QMoEOffload invalid token_phase.");
      if (counts) ++counts[token_phase];
      ++obs_phase_rows[token_phase];
      for (int rank = 0; rank < k; ++rank) {
        const int route = token * k + rank;
        const int expert = host_indices[route];
        if (expert == -2) continue;
        ++active_tile_routes;
        ORT_RETURN_IF(expert < 0 || expert >= num_experts_, "QMoEOffload invalid routed expert.");
        ORT_RETURN_IF(last_token[static_cast<size_t>(expert)] == token, "QMoEOffload duplicate routed expert.");
        last_token[static_cast<size_t>(expert)] = token;
        if (route_rows != nullptr || route_calls != nullptr) {
          const size_t statistic = static_cast<size_t>(token_phase) * static_cast<size_t>(num_experts_) +
                                   static_cast<size_t>(expert);
          if (route_rows) ++route_rows[statistic];
          if (route_calls) route_calls[statistic] = 1;
        }
        const int resident_slot = resident ? eff_expert_slot[expert] : -1;
        const int packed_peer = (resident_slot < 0 && use_peer_prefill && !peer_expert_slot_.empty())
                                    ? peer_expert_slot_[expert]
                                    : -1;
        if (resident_slot >= 0) {
          hits.push_back({resident_slot, route});
        } else if (packed_peer >= 0) {
          const size_t p_idx = static_cast<size_t>(packed_peer >> onnxruntime::moe_offload::kPeerSlotBits);
          const int p_slot = packed_peer & onnxruntime::moe_offload::kPeerSlotMask;
          if (p_idx < n_prefill_peers) {
            peer_hits_by_dev[p_idx].push_back({p_slot, route});
            ++total_tile_peer_hits;
          } else {
            expert_routes[expert].push_back(route);
          }
        } else {
          expert_routes[expert].push_back(route);
        }
        if (record_routes) {
          if (stage_obs_until_run_end) {
            staged_sync_routes.push_back({token_phase, expert, resident_slot >= 0});
          } else {
            RecordResidentRoute(token_phase, expert, resident_slot >= 0);
          }
        }
      }
    }
    if (!in_warmup && total_tile_peer_hits > 0) {
      peer_prefill_hit_routes_ += total_tile_peer_hits;
    }

    CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMetadata(unit_scales, identity, std::max(routes, kGroupedMoeMinRows), stream));
    const int hit_count = static_cast<int>(hits.size());
    int next_hit_offset = 0;
    auto run_hit_chunk = [&](int h_off) -> Status {
      const int chunk_hits = std::min(wave_route_slots, hit_count - h_off);
      const int compute_rows = nvfp4_mode_ ? chunk_hits : std::max(chunk_hits, kGroupedMoeMinRows);
      if (compute_rows > chunk_hits) {
        for (int row = chunk_hits; row < compute_rows; ++row) {
          host_hit_ids[h_off + row] = host_hit_ids[h_off];
          host_hit_compact[h_off + row] = host_hit_compact[h_off];
        }
        const size_t metadata_bytes = SafeInt<size_t>(compute_rows) * sizeof(int);
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(hit_ids + h_off, host_hit_ids + h_off, metadata_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(hit_compact + h_off, host_hit_compact + h_off, metadata_bytes, cudaMemcpyHostToDevice, stream));
      }
      if (is_bf16_) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
            reinterpret_cast<const __nv_bfloat16*>(input->DataRaw()) + activation_start,
            hit_ids + h_off, reinterpret_cast<__nv_bfloat16*>(gathered), compute_rows, hidden_size_, static_cast<int>(k_), stream));
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
            reinterpret_cast<const half*>(input->DataRaw()) + activation_start,
            hit_ids + h_off, reinterpret_cast<half*>(gathered), compute_rows, hidden_size_, static_cast<int>(k_), stream));
      }
      if (nvfp4_mode_) {
        ORT_RETURN_IF_ERROR(launch_nvfp4_gemv_pair(
            gathered, slab, eff_bank_offsets,
            EffectiveResidentFc1BiasPtr(),
            hit_compact + h_off, hit_ids + h_off, eff_physical_slots, compute_rows, wave_output, false,
            host_hit_compact + h_off));
      } else {
        runner_->runMoe(reinterpret_cast<half*>(gathered), nullptr, hit_compact + h_off, unit_scales,
                        slab + eff_bank_offsets[0], reinterpret_cast<const void*>(slab + eff_bank_offsets[4]), activation_type_,
                        slab + eff_bank_offsets[1], nullptr, quantization, compute_rows, hidden_size_, inter_size_,
                        eff_physical_slots, 1, workspace, reinterpret_cast<half*>(wave_output), permutation, parallelism, runner_activation, {}, stream);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
      }
      if (is_bf16_) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
            reinterpret_cast<const __nv_bfloat16*>(wave_output), hit_ids + h_off,
            reinterpret_cast<__nv_bfloat16*>(contributions), chunk_hits, hidden_size_, tile_rows, static_cast<int>(k_), stream));
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
            reinterpret_cast<const half*>(wave_output), hit_ids + h_off,
            reinterpret_cast<half*>(contributions), chunk_hits, hidden_size_, tile_rows, static_cast<int>(k_), stream));
      }
      return Status::OK();
    };
    auto run_hit_chunks = [&](int max_chunks) -> Status {
      for (int c = 0; c < max_chunks && next_hit_offset < hit_count; ++c) {
        ORT_RETURN_IF_ERROR(run_hit_chunk(next_hit_offset));
        next_hit_offset += wave_route_slots;
      }
      return Status::OK();
    };
    if (!hits.empty()) {
      // Hits arrive in ascending route order, so bucketing them by slot (stable) gives the (slot, route) order of a
      // sort in linear time.
      int max_slot = 0;
      for (const HitRoute& hit : hits) max_slot = std::max(max_slot, hit.slot);
      InlinedVector<int> slot_pos(static_cast<size_t>(max_slot) + 2, 0);
      for (const HitRoute& hit : hits) ++slot_pos[static_cast<size_t>(hit.slot) + 1];
      for (size_t s = 1; s < slot_pos.size(); ++s) slot_pos[s] += slot_pos[s - 1];
      for (const HitRoute& hit : hits) {
        const int row = slot_pos[static_cast<size_t>(hit.slot)]++;
        host_hit_ids[row] = hit.route;
        host_hit_compact[row] = hit.slot;
      }
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(hit_ids, host_hit_ids, SafeInt<size_t>(hit_count) * sizeof(int), cudaMemcpyHostToDevice, stream));
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(hit_compact, host_hit_compact, SafeInt<size_t>(hit_count) * sizeof(int), cudaMemcpyHostToDevice, stream));
      // A streaming tile runs one chunk of resident hits after each wave's GEMMs instead, so the landing ring's next
      // copies never wait behind all of them; whatever is left runs after the waves.
      if (!streaming) ORT_RETURN_IF_ERROR(run_hit_chunks(std::numeric_limits<int>::max()));
    }
    // Device-order sorting and skipping work across all device tiles; SkipUnrouted needs the whole prefill's routes, so
    // it runs only when the call is a single tile.
    const bool la_device_order = la_active && StreamLookaheadSelective() && stream_lookahead_->IsDeviceJob() &&
                                 !stream_promotion_reuse_;
    const bool la_selective = la_device_order && tile_rows == rows;
    if (la_selective) {
      stream_lookahead_->SkipUnrouted(
          [&](int expert) { return !expert_routes[static_cast<size_t>(expert)].empty(); });
    }
    if (stream_lookahead_) stream_lookahead_->SetPaused(false);

    auto parallel_runner = [&](ptrdiff_t count, auto& function) {
      if (unified_cpu_service_ && cpu_threads_ > 0) {
        SharedSpinPool(cpu_threads_).ParallelFor(count, function, pool_task_batch_);
      } else {
        OffloadParallelFor(context, count, function);
      }
    };
    const char* skip_experts = nullptr;
    int cpu_rows_written = 0;
    bool cpu_tail_executed = tile_no_cpu_tail;
    const bool is_monotonic_runner = (unified_cpu_service_ && cpu_threads_ > 0);
    auto run_cpu_tail_experts = [&]() {
      if (cpu_tail_executed) return;
      cpu_tail_executed = true;
      cpu_rows_written = is_bf16_
                             ? RunColdExperts(cpu_work, group_calls, reinterpret_cast<const BFloat16*>(host_input),
                                              tile_rows, reinterpret_cast<BFloat16*>(host_result), host_cpu_ids,
                                              resident || streaming, parallel_runner, skip_experts, is_monotonic_runner)
                             : RunColdExperts(cpu_work, group_calls, reinterpret_cast<const MLFloat16*>(host_input),
                                              tile_rows, reinterpret_cast<MLFloat16*>(host_result), host_cpu_ids,
                                              resident || streaming, parallel_runner, skip_experts, is_monotonic_runner);
    };

    uint64_t tile_stream_routes = 0;
    bool peer_has_work = false;
    std::array<bool, onnxruntime::moe_offload::kMaxPeerMoeDevices> peer_job_posted{};
    auto peer_wait_guard = gsl::finally([&]() {
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        if (peer_job_posted[p] && peer_engs[p] != nullptr) {
          static_cast<void>(peer_engs[p]->Wait());
        }
      }
    });
    std::array<InlinedVector<int>, onnxruntime::moe_offload::kMaxPeerMoeDevices> peer_stream_by_dev{};
    if (streaming) {
      stream_skip.assign(num_experts_, 0);
      stream_list.clear();
      static const bool scale_short_min_rows =
          ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SCALE_SHORT_STREAM_MIN_ROWS", 0) == 1;
      const int eff_stream_min_rows =
          tile_no_cpu_tail
              ? 1
              : (((resident_slots_ == 0 || scale_short_min_rows) && tile_rows < 512 && stream_min_rows_ > 2)
                     ? std::max(2, (stream_min_rows_ * tile_rows + 511) / 512)
                     : stream_min_rows_);
      for (int expert = 0; expert < num_experts_; ++expert) {
        if (static_cast<int>(expert_routes[expert].size()) >= eff_stream_min_rows) {
          stream_list.push_back(expert);
          stream_skip[expert] = 1;
        }
      }
      if (la_device_order) {
        std::stable_sort(stream_list.begin(), stream_list.end(), [&](int a, int b) {
          return static_cast<unsigned>(stream_lookahead_->SlotOf(a)) < static_cast<unsigned>(stream_lookahead_->SlotOf(b));
        });
      }
      const size_t cold_exp_bytes = resident_bank_bytes_[0] + resident_bank_bytes_[1];
      if (use_peer_prefill && !in_warmup && tile_rows >= 128 && stream_list.size() > 8 &&
          cold_exp_bytes >= (1200ULL << 10)) {
        // Balance total expert load across Primary GPU and up to 7 Peer GPUs, accounting for each Peer GPU's
        // resident experts already scheduled and avoiding DDR5 scale-transpose contention on small INT2/INT3 banks.
        const size_t total_active_exp =
            static_cast<size_t>(resident_slots_) + static_cast<size_t>(peer_resident_slots_) + stream_list.size();
        const size_t all_peers_pct = std::min<size_t>(82, 38 * n_prefill_peers / (1 + (n_prefill_peers - 1) / 2));
        const size_t peer_target = (total_active_exp * all_peers_pct) / 100;
        size_t rem_peer_n =
            (peer_target > static_cast<size_t>(peer_resident_slots_))
                ? std::min(stream_list.size() - 8, peer_target - static_cast<size_t>(peer_resident_slots_))
                : size_t{0};
        for (size_t p = 0; p < n_prefill_peers && rem_peer_n > 0 && stream_list.size() > 8; ++p) {
          const size_t share = (rem_peer_n + (n_prefill_peers - p) - 1) / (n_prefill_peers - p);
          const size_t take = std::min(share, stream_list.size() - 8);
          if (take == 0) break;
          const size_t cut = stream_list.size() - take;
          peer_stream_by_dev[p].assign(stream_list.begin() + static_cast<ptrdiff_t>(cut), stream_list.end());
          stream_list.resize(cut);
          rem_peer_n -= take;
        }
      }
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        if (!peer_hits_by_dev[p].empty() || !peer_stream_by_dev[p].empty()) {
          peer_has_work = true;
          break;
        }
      }
      if (peer_has_work && peer_engs[0] != nullptr) {
        float* h_prim_scales = peer_engs[0]->h_primary_scales;
        for (size_t p = 0; p < n_prefill_peers; ++p) {
          QMoESharedPeerPrefillEngine* peer_eng = peer_engs[p];
          if (peer_hits_by_dev[p].empty() && peer_stream_by_dev[p].empty()) continue;
          std::memset(peer_eng->h_peer_scales, 0, SafeInt<size_t>(routes) * sizeof(float));
          for (const auto& ph : peer_hits_by_dev[p]) {
            peer_eng->h_peer_scales[ph.route] = h_prim_scales[ph.route];
            h_prim_scales[ph.route] = 0.0f;
          }
          for (int pe : peer_stream_by_dev[p]) {
            for (int r : expert_routes[pe]) {
              peer_eng->h_peer_scales[r] = h_prim_scales[r];
              h_prim_scales[r] = 0.0f;
            }
          }
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            scales, h_prim_scales, SafeInt<size_t>(routes) * sizeof(float),
            cudaMemcpyHostToDevice, stream));

        const int peer_wave_cap = std::min(wave_experts, 16);
        for (size_t p_idx = 0; p_idx < n_prefill_peers; ++p_idx) {
          auto& peer_hits = peer_hits_by_dev[p_idx];
          auto& peer_stream_list = peer_stream_by_dev[p_idx];
          if (peer_hits.empty() && peer_stream_list.empty()) continue;
          QMoESharedPeerPrefillEngine* peer_eng = peer_engs[p_idx];
          const PeerDeviceRuntime& prt = peer_devices_[p_idx];

          if (!peer_hits.empty()) {
            std::sort(peer_hits.begin(), peer_hits.end(), [](const HitRoute& a, const HitRoute& b) {
              return a.slot != b.slot ? a.slot < b.slot : a.route < b.route;
            });
            for (size_t hi = 0; hi < peer_hits.size(); ++hi) {
              peer_eng->h_peer_hit_ids[hi] = peer_hits[hi].route;
              peer_eng->h_peer_hit_compact[hi] = peer_hits[hi].slot;
            }
          }
          const int peer_hit_count = static_cast<int>(peer_hits.size());

          peer_eng->Post([&, peer_eng, p_idx, peer_hit_count, peer_wave_cap, tile_rows, routes, tile_act_bytes]() -> Status {
            const PeerDeviceRuntime& prt_local = peer_devices_[p_idx];
            const InlinedVector<int>& p_stream_local = peer_stream_by_dev[p_idx];
            int prev_d = -1;
            const bool restore_d = (cudaGetDevice(&prev_d) == cudaSuccess && prev_d != prt_local.device_id);
            if (restore_d) CUDA_RETURN_IF_ERROR(cudaSetDevice(prt_local.device_id));
            auto rg = gsl::finally([prev_d, restore_d]() {
              if (restore_d) static_cast<void>(cudaSetDevice(prev_d));
            });

            cudaStream_t ps = peer_eng->peer_stream;
            if (peer_eng->primary_consumed_recorded && peer_eng->primary_consumed_event) {
              CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(ps, peer_eng->primary_consumed_event, 0));
            }

            const size_t p_route_slots = static_cast<size_t>(std::max(routes, kGroupedMoeMinRows));
            const size_t p_meta_ints = p_route_slots + static_cast<size_t>(stream_waves_max) * kGroupedMoeMinRows;
            size_t off = 0;
            auto* pd_scales = reinterpret_cast<float*>(peer_eng->d_peer_scratch + AddSlab(p_route_slots * sizeof(float), off));
            auto* pd_indices = reinterpret_cast<int*>(peer_eng->d_peer_scratch + AddSlab(p_route_slots * sizeof(int), off));
            auto* pd_identity = reinterpret_cast<int*>(peer_eng->d_peer_scratch + AddSlab(p_route_slots * sizeof(int), off));
            auto* pd_hit_ids = reinterpret_cast<int*>(peer_eng->d_peer_scratch + AddSlab(p_route_slots * sizeof(int), off));
            auto* pd_hit_compact = reinterpret_cast<int*>(peer_eng->d_peer_scratch + AddSlab(p_route_slots * sizeof(int), off));
            auto* pd_stream_ids = reinterpret_cast<int*>(peer_eng->d_peer_scratch + AddSlab(p_meta_ints * sizeof(int), off));
            auto* pd_stream_compact = reinterpret_cast<int*>(peer_eng->d_peer_scratch + AddSlab(p_meta_ints * sizeof(int), off));
            uint8_t* pd_contributions = peer_eng->d_peer_scratch + AddSlab(SafeInt<size_t>(routes) * hidden_size_ * elem_size, off);
            uint8_t* pd_route_bias = (!int3_bank_mode_ && prt_local.fc2_bias_gpu != nullptr)
                                         ? (peer_eng->d_peer_scratch + AddSlab(SafeInt<size_t>(routes) * hidden_size_ * elem_size, off))
                                         : nullptr;
            uint8_t* pd_gathered = peer_eng->d_peer_scratch + AddSlab(p_route_slots * hidden_size_ * elem_size, off);
            uint8_t* pd_wave_out = peer_eng->d_peer_scratch + AddSlab(p_route_slots * hidden_size_ * elem_size, off);
            uint8_t* pd_inter_buf = peer_eng->d_peer_scratch + AddSlab(p_route_slots * inter_size_ * elem_size, off);
            int* pd_int3_ws = int3_bank_mode_
                                  ? reinterpret_cast<int*>(peer_eng->d_peer_scratch + AddSlab((p_route_slots * 4 + 16) * sizeof(int), off))
                                  : nullptr;

            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                peer_eng->d_peer_in, peer_eng->h_tile_in, tile_act_bytes, cudaMemcpyHostToDevice, ps));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                pd_scales, peer_eng->h_peer_scales, SafeInt<size_t>(routes) * sizeof(float), cudaMemcpyHostToDevice, ps));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                pd_indices, host_indices, SafeInt<size_t>(routes) * sizeof(int), cudaMemcpyHostToDevice, ps));
            if (pd_route_bias != nullptr) {
              CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMetadata(nullptr, pd_identity, std::max(routes, kGroupedMoeMinRows), ps));
            }

            auto launch_peer_gemv_pair = [&](const void* act_in, const uint8_t* w_base,
                                             const std::array<size_t, 6>& bank_offs,
                                             const int* expert_map, const int* route_ids_dev,
                                             int num_exp, int num_r, void* out_buf) -> Status {
              const uint8_t* fc1_w = w_base + bank_offs[0];
              const uint8_t* fc2_w = w_base + bank_offs[1];
              const uint8_t* fc1_s = w_base + bank_offs[2];
              const uint8_t* fc2_s = w_base + bank_offs[3];
              if (int3_bank_mode_) {
                Int3MoeParams p{};
                p.tensor_core_min_routes = int3_tc_min_routes_;
                p.input = act_in;
                p.output = nullptr;
                p.activation = pd_inter_buf;
                p.fc2_partial = out_buf;
                p.experts = expert_map;
                p.num_experts = num_exp;
                p.fc1 = {fc1_w, fc1_s, nullptr, nullptr, 3};
                p.fc2 = {fc2_w, fc2_s, nullptr, prt_local.fc2_bias_gpu, 3};
                p.rows = num_r;
                p.hidden = hidden_size_;
                p.intermediate = inter_size_;
                p.top_k = 1;
                p.block_size = int3_block_size_;
                p.alpha = activation_alpha_;
                p.beta = activation_beta_;
                p.limit = swiglu_limit_;
                p.is_bfloat16 = is_bf16_;
                p.source_route_ids = nullptr;
                p.fc2_bias_route_ids = route_ids_dev;
                p.fc2_bias_expert_indices = pd_indices;
                p.input_is_gathered = true;
                p.total_routes_override = num_r;
                p.grouped_workspace =
                    (!disable_int3_tc_prefill_ && num_r >= 32 && num_exp > 0 && num_exp <= 512) ? pd_int3_ws : nullptr;
                CUDA_RETURN_IF_ERROR(LaunchInt3Moe(p, ps, nullptr, nullptr));
                return Status::OK();
              }
              if (int2_bank_mode_) {
                if (is_bf16_) {
                  const int64_t* const sorted_tag = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(1));
                  gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint2b_t>(
                      static_cast<const __nv_bfloat16*>(act_in),
                      reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
                      reinterpret_cast<const __nv_bfloat16*>(fc1_s),
                      nullptr,
                      reinterpret_cast<__nv_bfloat16*>(pd_inter_buf),
                      sorted_tag, expert_map, num_exp, num_r, inter_size_, hidden_size_, int2_block_size_, prt_local.sm,
                      runner_activation, nullptr, num_r, nullptr, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
                      ,
                      moe_tc_min_rows_
#endif
                  );
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                  gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint2b_t>(
                      reinterpret_cast<const __nv_bfloat16*>(pd_inter_buf),
                      reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
                      reinterpret_cast<const __nv_bfloat16*>(fc2_s),
                      nullptr,
                      static_cast<__nv_bfloat16*>(out_buf),
                      sorted_tag, expert_map, num_exp, num_r, hidden_size_, inter_size_, int2_block_size_, prt_local.sm, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
                      ,
                      moe_tc_min_rows_
#endif
                  );
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                } else {
                  gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint2b_t>(
                      static_cast<const half*>(act_in),
                      reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
                      reinterpret_cast<const half*>(fc1_s),
                      nullptr,
                      reinterpret_cast<half*>(pd_inter_buf),
                      nullptr, expert_map, num_exp, num_r, inter_size_, hidden_size_, int2_block_size_, prt_local.sm,
                      runner_activation, nullptr, num_r, nullptr, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
                      ,
                      moe_tc_min_rows_
#endif
                  );
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                  gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint2b_t>(
                      reinterpret_cast<const half*>(pd_inter_buf),
                      reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
                      reinterpret_cast<const half*>(fc2_s),
                      nullptr,
                      static_cast<half*>(out_buf),
                      nullptr, expert_map, num_exp, num_r, hidden_size_, inter_size_, int2_block_size_, prt_local.sm, ps
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
                      ,
                      moe_tc_min_rows_
#endif
                  );
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                }
                return Status::OK();
              }
              if (int4_bank_mode_) {
                if (is_bf16_) {
                  gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint4b_t>(
                      static_cast<const __nv_bfloat16*>(act_in),
                      reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
                      reinterpret_cast<const __nv_bfloat16*>(fc1_s),
                      nullptr,
                      reinterpret_cast<__nv_bfloat16*>(pd_inter_buf),
                      nullptr, expert_map, num_exp, num_r, inter_size_, hidden_size_, 32, prt_local.sm,
                      runner_activation, nullptr, num_r, nullptr, ps, moe_tc_min_rows_);
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                  gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint4b_t>(
                      reinterpret_cast<const __nv_bfloat16*>(pd_inter_buf),
                      reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
                      reinterpret_cast<const __nv_bfloat16*>(fc2_s),
                      nullptr,
                      static_cast<__nv_bfloat16*>(out_buf),
                      nullptr, expert_map, num_exp, num_r, hidden_size_, inter_size_, 32, prt_local.sm, ps, moe_tc_min_rows_);
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                } else {
                  gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint4b_t>(
                      static_cast<const half*>(act_in),
                      reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
                      reinterpret_cast<const half*>(fc1_s),
                      nullptr,
                      reinterpret_cast<half*>(pd_inter_buf),
                      nullptr, expert_map, num_exp, num_r, inter_size_, hidden_size_, 32, prt_local.sm,
                      runner_activation, nullptr, num_r, nullptr, ps, moe_tc_min_rows_);
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                  gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint4b_t>(
                      reinterpret_cast<const half*>(pd_inter_buf),
                      reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
                      reinterpret_cast<const half*>(fc2_s),
                      nullptr,
                      static_cast<half*>(out_buf),
                      nullptr, expert_map, num_exp, num_r, hidden_size_, inter_size_, 32, prt_local.sm, ps, moe_tc_min_rows_);
                  CUDA_RETURN_IF_ERROR(cudaGetLastError());
                }
                return Status::OK();
              }
              const float* fc1_g = reinterpret_cast<const float*>(w_base + bank_offs[4]);
              const float* fc2_g = reinterpret_cast<const float*>(w_base + bank_offs[5]);
              if (relu2_mode_) {
                const float clamp = std::isfinite(swiglu_limit_) && swiglu_limit_ > 0.0f ? swiglu_limit_ : 0.0f;
                return is_bf16_
                           ? LaunchMxfp4Relu2ExpertPair<__nv_bfloat16>(
                                 act_in, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g, pd_inter_buf, out_buf, expert_map,
                                 num_exp, num_r, inter_size_, hidden_size_, prt_local.sm, clamp, ps)
                           : LaunchMxfp4Relu2ExpertPair<half>(
                                 act_in, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g, pd_inter_buf, out_buf, expert_map,
                                 num_exp, num_r, inter_size_, hidden_size_, prt_local.sm, clamp, ps);
              }
              const int fp4_group = mxfp4_mode_ ? 32 : 16;
              if (is_bf16_) {
                gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<__nv_bfloat16>(
                    static_cast<const __nv_bfloat16*>(act_in), fc1_w,
                    nullptr, fc1_s, fc1_g, nullptr,
                    reinterpret_cast<__nv_bfloat16*>(pd_inter_buf), nullptr, expert_map, num_exp,
                    num_r, inter_size_, hidden_size_, fp4_group, prt_local.sm, runner_activation,
                    gemv::MoeGemvConfig::kDefault, false, true, nullptr, num_r, ps, true, false);
                CUDA_RETURN_IF_ERROR(cudaGetLastError());
                gemv::launch_moe_gemv_fp4_symmetric<__nv_bfloat16>(
                    reinterpret_cast<const __nv_bfloat16*>(pd_inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
                    static_cast<__nv_bfloat16*>(out_buf), nullptr, expert_map, num_exp,
                    num_r, hidden_size_, inter_size_, fp4_group, prt_local.sm, gemv::MoeGemvConfig::kDefault,
                    false, true, ps, true, false);
                CUDA_RETURN_IF_ERROR(cudaGetLastError());
              } else {
                gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<half>(
                    static_cast<const half*>(act_in), fc1_w,
                    nullptr, fc1_s, fc1_g, nullptr,
                    reinterpret_cast<half*>(pd_inter_buf), nullptr, expert_map, num_exp,
                    num_r, inter_size_, hidden_size_, fp4_group, prt_local.sm, runner_activation,
                    gemv::MoeGemvConfig::kDefault, false, true, nullptr, num_r, ps, true, false);
                CUDA_RETURN_IF_ERROR(cudaGetLastError());
                gemv::launch_moe_gemv_fp4_symmetric<half>(
                    reinterpret_cast<const half*>(pd_inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
                    static_cast<half*>(out_buf), nullptr, expert_map, num_exp,
                    num_r, hidden_size_, inter_size_, fp4_group, prt_local.sm, gemv::MoeGemvConfig::kDefault,
                    false, true, ps, true, false);
                CUDA_RETURN_IF_ERROR(cudaGetLastError());
              }
              return Status::OK();
            };

            if (peer_hit_count > 0) {
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                  pd_hit_ids, peer_eng->h_peer_hit_ids, SafeInt<size_t>(peer_hit_count) * sizeof(int),
                  cudaMemcpyHostToDevice, ps));
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                  pd_hit_compact, peer_eng->h_peer_hit_compact, SafeInt<size_t>(peer_hit_count) * sizeof(int),
                  cudaMemcpyHostToDevice, ps));
              for (int h_off = 0; h_off < peer_hit_count; h_off += static_cast<int>(p_route_slots)) {
                const int ch = std::min(static_cast<int>(p_route_slots), peer_hit_count - h_off);
                if (is_bf16_) {
                  CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
                      reinterpret_cast<const __nv_bfloat16*>(peer_eng->d_peer_in),
                      pd_hit_ids + h_off, reinterpret_cast<__nv_bfloat16*>(pd_gathered), ch, hidden_size_,
                      static_cast<int>(k_), ps));
                } else {
                  CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
                      reinterpret_cast<const half*>(peer_eng->d_peer_in),
                      pd_hit_ids + h_off, reinterpret_cast<half*>(pd_gathered), ch, hidden_size_,
                      static_cast<int>(k_), ps));
                }
                ORT_RETURN_IF_ERROR(launch_peer_gemv_pair(
                    pd_gathered, prt_local.resident_slab, prt_local.bank_offsets,
                    pd_hit_compact + h_off, pd_hit_ids + h_off, prt_local.resident_slots, ch, pd_wave_out));
                if (is_bf16_) {
                  CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
                      reinterpret_cast<const __nv_bfloat16*>(pd_wave_out), pd_hit_ids + h_off,
                      reinterpret_cast<__nv_bfloat16*>(pd_contributions), ch, hidden_size_,
                      tile_rows, static_cast<int>(k_), ps));
                } else {
                  CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
                      reinterpret_cast<const half*>(pd_wave_out), pd_hit_ids + h_off,
                      reinterpret_cast<half*>(pd_contributions), ch, hidden_size_,
                      tile_rows, static_cast<int>(k_), ps));
                }
              }
            }

            if (!p_stream_local.empty()) {
              std::array<std::array<size_t, 6>, 2> p_wave_offs{};
              size_t p_landing_bytes = 0;
              for (auto& offs_b : p_wave_offs) {
                for (size_t b = 0; b < offs_b.size(); ++b) {
                  offs_b[b] = AddSlab(SafeInt<size_t>(resident_bank_bytes_[b]) * peer_wave_cap, p_landing_bytes);
                }
              }
              const bool xpose_s = int4_bank_mode_ || int2_bank_mode_;
              const size_t one_s1 = SafeInt<size_t>(peer_wave_cap) * resident_bank_bytes_[2];
              const size_t one_s2 = SafeInt<size_t>(peer_wave_cap) * resident_bank_bytes_[3];
              const size_t one_w1 = SafeInt<size_t>(peer_wave_cap) * resident_bank_bytes_[0];
              const size_t one_w2 = SafeInt<size_t>(peer_wave_cap) * resident_bank_bytes_[1];
              const size_t p_stage_pinned = 2 * (one_w1 + one_w2 + one_s1 + one_s2);
              const size_t p_scnt = p_stream_local.size();
              const size_t pw0 = (peer_wave_cap > 8 && p_scnt > 8) ? size_t{8} : static_cast<size_t>(peer_wave_cap);
              const int p_waves = (p_scnt <= pw0)
                                      ? 1
                                      : (1 + static_cast<int>((p_scnt - pw0 + peer_wave_cap - 1) / peer_wave_cap));
              auto& pring = peer_eng->landing_ring;
              std::lock_guard<std::mutex> pring_lk(pring.mutex);
              ORT_RETURN_IF_ERROR(pring.Ensure(prt_local.device_id, p_landing_bytes, p_stage_pinned,
                                               static_cast<size_t>(std::max(p_waves, 2))));

              const uint8_t* fc1_w_b = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw());
              const uint8_t* fc2_w_b = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw());
              const uint8_t* fc1_s_b = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw());
              const uint8_t* fc2_s_b = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw());
              const float* fc1_g_b = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
              const float* fc2_g_b = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
              const size_t w1_b = resident_bank_bytes_[0];
              const size_t w1_h = (w1_b / 2) & ~size_t{63};
              const size_t w2_b = resident_bank_bytes_[1];
              const size_t s1_b = resident_bank_bytes_[2];
              const size_t s2_b = resident_bank_bytes_[3];

              size_t p_meta_off = 0;
              for (int pw = 0; pw < p_waves; ++pw) {
                const int pb = pw & 1;
                const size_t p_first = (pw == 0) ? size_t{0} : (pw0 + static_cast<size_t>(pw - 1) * peer_wave_cap);
                const size_t p_cap = (pw == 0) ? pw0 : static_cast<size_t>(peer_wave_cap);
                const int p_cnt = static_cast<int>(std::min<size_t>(p_cap, p_scnt - p_first));
                const auto& offs = p_wave_offs[pb];

                if (pw >= 2) {
                  CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(pring.copy_stream, pring.gemm_done[pw - 2], 0));
                  CUDA_RETURN_IF_ERROR(cudaEventSynchronize(pring.copy_done[pw - 2]));
                } else if (pring.bank_has_gemm[pb]) {
                  CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(pring.copy_stream, pring.last_gemm_done[pb], 0));
                  CUDA_RETURN_IF_ERROR(cudaEventSynchronize(pring.landing_ready[pb]));
                }

                uint8_t* pw_w1 = pring.pinned + static_cast<size_t>(pb) * (one_w1 + one_w2);
                uint8_t* pw_w2 = pw_w1 + one_w1;
                uint8_t* pw_s1 = pring.pinned + 2 * (one_w1 + one_w2) + static_cast<size_t>(pb) * (one_s1 + one_s2);
                uint8_t* pw_s2 = pw_s1 + one_s1;

                peer_eng->ParallelStage(static_cast<ptrdiff_t>(p_cnt) * 4, [&](ptrdiff_t task_idx) noexcept {
                  ScopedPrefillMemoryPriority low_mem_prio;
                  const int r = static_cast<int>(task_idx >> 2);
                  const int part = static_cast<int>(task_idx & 3);
                  const int exp_id = p_stream_local[p_first + static_cast<size_t>(r)];
                  if (part == 0) {
                    std::memcpy(pw_w1 + static_cast<size_t>(r) * w1_b,
                                fc1_w_b + static_cast<size_t>(exp_id) * w1_b, w1_h);
                  } else if (part == 1) {
                    std::memcpy(pw_w1 + static_cast<size_t>(r) * w1_b + w1_h,
                                fc1_w_b + static_cast<size_t>(exp_id) * w1_b + w1_h, w1_b - w1_h);
                  } else if (part == 2) {
                    std::memcpy(pw_w2 + static_cast<size_t>(r) * w2_b,
                                fc2_w_b + static_cast<size_t>(exp_id) * w2_b, w2_b);
                  } else if (xpose_s) {
                    CopyOrTransposeScaleBankToHost(2, fc1_s_b + static_cast<size_t>(exp_id) * s1_b,
                                                   pw_s1 + static_cast<size_t>(r) * s1_b);
                    CopyOrTransposeScaleBankToHost(3, fc2_s_b + static_cast<size_t>(exp_id) * s2_b,
                                                   pw_s2 + static_cast<size_t>(r) * s2_b);
                  } else {
                    std::memcpy(pw_s1 + static_cast<size_t>(r) * s1_b,
                                fc1_s_b + static_cast<size_t>(exp_id) * s1_b, s1_b);
                    std::memcpy(pw_s2 + static_cast<size_t>(r) * s2_b,
                                fc2_s_b + static_cast<size_t>(exp_id) * s2_b, s2_b);
                  }
                });

                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    pring.landing + offs[0], pw_w1, static_cast<size_t>(p_cnt) * w1_b,
                    cudaMemcpyHostToDevice, pring.copy_stream));
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    pring.landing + offs[1], pw_w2, static_cast<size_t>(p_cnt) * w2_b,
                    cudaMemcpyHostToDevice, pring.copy_stream));
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    pring.landing + offs[2], pw_s1, static_cast<size_t>(p_cnt) * s1_b,
                    cudaMemcpyHostToDevice, pring.copy_stream));
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    pring.landing + offs[3], pw_s2, static_cast<size_t>(p_cnt) * s2_b,
                    cudaMemcpyHostToDevice, pring.copy_stream));
                if (!int4_bank_mode_ && !int3_bank_mode_ && !int2_bank_mode_) {
                  for (int r = 0; r < p_cnt; ++r) {
                    const int exp_id = p_stream_local[p_first + static_cast<size_t>(r)];
                    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                        pring.landing + offs[4] + static_cast<size_t>(r) * sizeof(float),
                        fc1_g_b + exp_id, sizeof(float), cudaMemcpyHostToDevice, pring.copy_stream));
                    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                        pring.landing + offs[5] + static_cast<size_t>(r) * sizeof(float),
                        fc2_g_b + exp_id, sizeof(float), cudaMemcpyHostToDevice, pring.copy_stream));
                  }
                }
                static_cast<void>(cudaStreamQuery(pring.copy_stream));
                CUDA_RETURN_IF_ERROR(cudaEventRecord(pring.copy_done[pw], pring.copy_stream));
                CUDA_RETURN_IF_ERROR(cudaEventRecord(pring.landing_ready[pb], pring.copy_stream));

                size_t pw_routes = 0;
                for (int local = 0; local < p_cnt; ++local) {
                  for (const int route : expert_routes[p_stream_local[p_first + static_cast<size_t>(local)]]) {
                    peer_eng->h_peer_stream_ids[p_meta_off + pw_routes] = route;
                    peer_eng->h_peer_stream_compact[p_meta_off + pw_routes] = local;
                    ++pw_routes;
                  }
                }
                const int pw_rcnt = static_cast<int>(pw_routes);
                CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(ps, pring.copy_done[pw], 0));
                if (pw_rcnt > 0) {
                  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                      pd_stream_ids + p_meta_off, peer_eng->h_peer_stream_ids + p_meta_off,
                      static_cast<size_t>(pw_rcnt) * sizeof(int), cudaMemcpyHostToDevice, ps));
                  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                      pd_stream_compact + p_meta_off, peer_eng->h_peer_stream_compact + p_meta_off,
                      static_cast<size_t>(pw_rcnt) * sizeof(int), cudaMemcpyHostToDevice, ps));
                  for (int w_off = 0; w_off < pw_rcnt; w_off += static_cast<int>(p_route_slots)) {
                    const int cw = std::min(static_cast<int>(p_route_slots), pw_rcnt - w_off);
                    if (is_bf16_) {
                      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
                          reinterpret_cast<const __nv_bfloat16*>(peer_eng->d_peer_in),
                          pd_stream_ids + p_meta_off + w_off, reinterpret_cast<__nv_bfloat16*>(pd_gathered),
                          cw, hidden_size_, static_cast<int>(k_), ps));
                    } else {
                      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
                          reinterpret_cast<const half*>(peer_eng->d_peer_in),
                          pd_stream_ids + p_meta_off + w_off, reinterpret_cast<half*>(pd_gathered),
                          cw, hidden_size_, static_cast<int>(k_), ps));
                    }
                    ORT_RETURN_IF_ERROR(launch_peer_gemv_pair(
                        pd_gathered, pring.landing, offs,
                        pd_stream_compact + p_meta_off + w_off, pd_stream_ids + p_meta_off + w_off,
                        p_cnt, cw, pd_wave_out));
                    if (is_bf16_) {
                      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
                          reinterpret_cast<const __nv_bfloat16*>(pd_wave_out), pd_stream_ids + p_meta_off + w_off,
                          reinterpret_cast<__nv_bfloat16*>(pd_contributions), cw, hidden_size_,
                          tile_rows, static_cast<int>(k_), ps));
                    } else {
                      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
                          reinterpret_cast<const half*>(pd_wave_out), pd_stream_ids + p_meta_off + w_off,
                          reinterpret_cast<half*>(pd_contributions), cw, hidden_size_,
                          tile_rows, static_cast<int>(k_), ps));
                    }
                  }
                }
                CUDA_RETURN_IF_ERROR(cudaEventRecord(pring.gemm_done[pw], ps));
                CUDA_RETURN_IF_ERROR(cudaEventRecord(pring.last_gemm_done[pb], ps));
                pring.bank_has_gemm[pb] = true;
                p_meta_off += pw_routes;
              }
            }

            if (pd_route_bias != nullptr) {
              if (is_bf16_) {
                CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
                    reinterpret_cast<const __nv_bfloat16*>(prt_local.fc2_bias_gpu), pd_indices, pd_identity,
                    reinterpret_cast<__nv_bfloat16*>(pd_route_bias), routes, hidden_size_, num_experts_, ps));
              } else {
                CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
                    reinterpret_cast<const half*>(prt_local.fc2_bias_gpu), pd_indices, pd_identity,
                    reinterpret_cast<half*>(pd_route_bias), routes, hidden_size_, num_experts_, ps));
              }
            }

            if (is_bf16_) {
              CUDA_RETURN_IF_ERROR(LaunchQMoEPrefillFinalizeSparseRoutesF32(
                  reinterpret_cast<const __nv_bfloat16*>(pd_contributions),
                  reinterpret_cast<const __nv_bfloat16*>(pd_route_bias),
                  pd_scales, reinterpret_cast<float*>(peer_eng->d_peer_out),
                  tile_rows, hidden_size_, static_cast<int>(k_), ps));
            } else {
              CUDA_RETURN_IF_ERROR(LaunchQMoEPrefillFinalizeSparseRoutesF32(
                  reinterpret_cast<const half*>(pd_contributions),
                  reinterpret_cast<const half*>(pd_route_bias),
                  pd_scales, reinterpret_cast<float*>(peer_eng->d_peer_out),
                  tile_rows, hidden_size_, static_cast<int>(k_), ps));
            }
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                peer_eng->h_tile_out, peer_eng->d_peer_out,
                SafeInt<size_t>(tile_rows) * hidden_size_ * sizeof(float), cudaMemcpyDeviceToHost, ps));
            CUDA_RETURN_IF_ERROR(cudaEventRecord(peer_eng->done_event, ps));
            cudaError_t pq = cudaStreamQuery(ps);
            if (pq != cudaSuccess && pq != cudaErrorNotReady) return CUDA_CALL(pq);
            return Status::OK();
          });
          peer_job_posted[p_idx] = true;
          (void)prt;
        }
      }
      skip_experts = stream_skip.data();
      auto& shared = *stream_shared_;
      const size_t stream_count = stream_list.size();
      const size_t wave0_experts =
          (wave_experts > 8 && stream_count > 8 &&
           (1 + static_cast<int>((stream_count - 8 + wave_experts - 1) / wave_experts)) <=
               static_cast<int>(shared.copy_done.size()))
              ? size_t{8}
              : static_cast<size_t>(wave_experts);
      const int waves = (stream_count == 0)
                            ? 0
                            : (stream_count <= wave0_experts
                                   ? 1
                                   : (1 + static_cast<int>((stream_count - wave0_experts + wave_experts - 1) / wave_experts)));
#if defined(_WIN32)
      if (!in_warmup && start == 0 && (int4_bank_mode_ || int2_bank_mode_ || (int3_bank_mode_ && !expert_blocks_)) &&
          !eff_wave_bounded_cache &&
          nvfp4_fc1_w_ && nvfp4_fc2_w_ && nvfp4_fc1_s_ && nvfp4_fc2_s_) {
        // 0 = off, 1 = async read on MappedPrefetchService (default), 2 = synchronous read on this thread.
        static const int win_prefetch_mode =
            ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFETCH_MMAP", 1);
        MEMORYSTATUSEX pf_mem_stat{};
        pf_mem_stat.dwLength = sizeof(pf_mem_stat);
        const bool has_free_phys =
            GlobalMemoryStatusEx(&pf_mem_stat) && pf_mem_stat.ullAvailPhys >= (512ULL << 20);
        const bool already_cached_high_ram =
            mapped_prefetched_once_.load(std::memory_order_relaxed) &&
            pf_mem_stat.ullTotalPhys >= (48ULL << 30) &&
            pf_mem_stat.ullAvailPhys >= (4ULL << 30) &&
            std::getenv("ORT_QMOE_WIN_PREFETCH_MMAP") == nullptr;
        if ((win_prefetch_mode == 1 || win_prefetch_mode == 2) && has_free_phys && !already_cached_high_ram) {
          const uint8_t* bank_base[4] = {static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
                                         static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
                                         static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
                                         static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw())};
          MappedPrefetchRanges ranges;
          ranges.reserve(256);
          auto is_routed_stream_expert = [&](int exp_id) noexcept {
            return !stream_skip.empty() ? (stream_skip[exp_id] != 0) : !expert_routes[exp_id].empty();
          };
          for (int exp_id = 0; exp_id < num_experts_;) {
            if (!is_routed_stream_expert(exp_id)) {
              ++exp_id;
              continue;
            }
            int end_exp = exp_id + 1;
            while (end_exp < num_experts_ && is_routed_stream_expert(end_exp)) {
              ++end_exp;
            }
            const size_t span_cnt = static_cast<size_t>(end_exp - exp_id);
            for (int b = 0; b < 4; ++b) {
              ranges.push_back({const_cast<uint8_t*>(bank_base[b] + static_cast<size_t>(exp_id) * resident_bank_bytes_[b]),
                                span_cnt * resident_bank_bytes_[b]});
            }
            exp_id = end_exp;
          }
          if (!ranges.empty() && win_prefetch_mode == 1) {
            MappedPrefetchService::Instance().Post(std::move(ranges), PrefillMemoryPriority());
          } else if (!ranges.empty()) {
            ScopedPrefillMemoryPriority low_memory_priority;
            static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), static_cast<ULONG_PTR>(ranges.size()), ranges.data(), 0));
          }
        }
      }
      // Read upcoming layers' streamed experts while this layer prefills, overlapping multiple layers across the
      // prefetch worker pool to drive higher NVMe queue depth while deduplicating per controller run_id.
      static const int lookahead_min_rows =
          ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFILL_LOOKAHEAD_MIN_ROWS", 1024);
      static const int lookahead_layers =
          std::clamp(ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFILL_LOOKAHEAD_LAYERS", 1), 0, 8);
      if (start == 0 && lookahead_min_rows > 0 && lookahead_layers > 0 &&
          tile_rows >= lookahead_min_rows && IsDirectMappedIntBank()) {
        const void* scope = session_controller_.get();
        const uint64_t cur_run_id = session_controller_ ? session_controller_->CurrentRunId() : 0;
        std::lock_guard<std::mutex> lock(g_mapped_layers_mutex);
        g_mapped_layers[{scope, layer_index_}] = this;
        if (!in_warmup) {
          for (int d = 1; d <= lookahead_layers; ++d) {
            const auto next = g_mapped_layers.find({scope, layer_index_ + d});
            if (next != g_mapped_layers.end()) {
              static_cast<void>(next->second->PostMappedNonResidentPrefetch(cur_run_id));
            }
          }
        }
      }
#endif
      size_t meta_offset = 0;
      std::array<InlinedVector<int32_t>, 2> bank_leased_experts;
      auto release_bank_leases = [&](int b_idx) noexcept {
        if (!bank_leased_experts[b_idx].empty()) {
          eff_wave_store.ReleaseGroupLeases(
              bank_leased_experts[b_idx].data(), bank_leased_experts[b_idx].size());
          bank_leased_experts[b_idx].clear();
        }
      };
      struct BankLeaseGuard {
        cudaStream_t copy_stream;
        qmoe_shared::FileExpertStore* store;
        std::array<InlinedVector<int32_t>, 2>* banks;
        ~BankLeaseGuard() noexcept {
          if (!(*banks)[0].empty() || !(*banks)[1].empty()) {
            const qmoe_shared::ExpertLeaseGroup groups[] = {
                {(*banks)[0].data(), (*banks)[0].size()},
                {(*banks)[1].data(), (*banks)[1].size()}};
            if (!qmoe_shared::ReleaseExpertLeaseGroupsAfterDeviceReads(
                    *store, groups, 2, &SynchronizeStreamBarrier, copy_stream)) {
              std::fprintf(stderr, "QMoEOffload could not confirm streaming copies completed; expert cache pins retained.\n");
            }
          }
        }
      } bank_lease_guard{shared.copy_stream, &eff_wave_store, &bank_leased_experts};
      // A wave DMAs from the prestaged job when all its experts have slots; it waits for those slots to be staged.
      auto la_wave_ready = [&](size_t first, int count) -> bool {
        la_slots.resize(static_cast<size_t>(count));
        int needed = 0;
        for (int r = 0; r < count; ++r) {
          const int slot = stream_lookahead_->SlotOf(stream_list[first + static_cast<size_t>(r)]);
          if (slot < 0) return false;
          la_slots[static_cast<size_t>(r)] = slot;
          needed = std::max(needed, slot + 1);
        }
        return stream_lookahead_->WaitReady(needed, &la_wait_ns);
      };
      if (la_active) la_total_waves += waves;
      for (int wave = 0; wave < waves; ++wave) {
        const int bank_idx = wave & 1;
        const size_t first = (wave == 0) ? size_t{0} : (wave0_experts + static_cast<size_t>(wave - 1) * wave_experts);
        const size_t cur_wave_cap = (wave == 0) ? wave0_experts : static_cast<size_t>(wave_experts);
        const int count = static_cast<int>(std::min<size_t>(cur_wave_cap, stream_count - first));
        auto offsets = wave_bank_offsets[bank_idx];
        uint8_t* landing = shared.landing;
        bool unrecorded_direct_read = false;
        const auto drain_direct_on_error = gsl::finally([&]() {
          if (unrecorded_direct_read) static_cast<void>(cudaStreamSynchronize(stream));
        });
        const bool device_ready = la_active && stream_lookahead_->IsDeviceJob() && !stream_promotion_reuse_ &&
                                  la_wave_ready(first, count);
        // Both lists are in slot order. The relu2 runner can use slot IDs with gaps within this span.
        const bool direct = device_ready && (relu2_mode_ || la_slots.back() - la_slots.front() == count - 1);
        const int weight_slots = direct ? la_slots.back() - la_slots.front() + 1 : count;

        // Event-ordered landing ring reuse across waves and across layers (v3 Section 7.6 / F5).
        if (!direct && wave >= 2) {
          CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(shared.copy_stream, shared.gemm_done[wave - 2], 0));
        } else if (!direct) {
          if (shared.bank_has_gemm[bank_idx]) {
            CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(shared.copy_stream, shared.last_gemm_done[bank_idx], 0));
          }
        }
        if (!direct && shared.bank_has_promotion[bank_idx]) {
          CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(shared.copy_stream, shared.promotion_read_done[bank_idx], 0));
          shared.bank_has_promotion[bank_idx] = false;
        }

        if (direct) {
          ORT_RETURN_IF_ERROR(stream_lookahead_->WaitForDeviceBatch(la_slots.back(), stream));
          landing = stream_lookahead_->DeviceSlice(la_slots.front(), offsets);
          unrecorded_direct_read = true;
          ++la_direct_waves;
          ++la_waves;
        } else if (int4_bank_mode_ || int2_bank_mode_ || (int3_bank_mode_ && !expert_blocks_)) {
          const bool xpose_scales = int4_bank_mode_ || int2_bank_mode_;
          if (wave >= 2) {
            CUDA_RETURN_IF_ERROR(cudaEventSynchronize(shared.copy_done[wave - 2]));
            release_bank_leases(bank_idx);
          }
          if (stage_weight_banks == 1 && wave == 1) {
            CUDA_RETURN_IF_ERROR(cudaEventSynchronize(shared.copy_done[0]));
          } else if (stage_weight_banks == 1 && wave >= 2) {
            CUDA_RETURN_IF_ERROR(cudaEventSynchronize(shared.copy_done[wave - 1]));
          }
          const size_t w1_span = stage_weights_pinned
                                     ? static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[0])
                                     : size_t{0};
          const size_t w2_span = stage_weights_pinned
                                     ? static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[1])
                                     : size_t{0};
          const size_t s1_span = static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[2]);
          const size_t s2_span = static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[3]);
          const int w_bank_idx = (stage_weight_banks == 2) ? bank_idx : 0;
          uint8_t* wave_w1_pinned =
              pinned_base + wave_stage_offset + static_cast<size_t>(w_bank_idx) * (w1_span + w2_span);
          uint8_t* wave_w2_pinned = wave_w1_pinned + w1_span;
          uint8_t* wave_s1_pinned =
              pinned_base + wave_stage_offset + static_cast<size_t>(stage_weight_banks) * (w1_span + w2_span) +
              static_cast<size_t>(bank_idx) * (s1_span + s2_span);
          uint8_t* wave_s2_pinned = wave_s1_pinned + s1_span;
          if (eff_wave_bounded_cache) {
            EffectiveScoreOwner()->host_slot_table_dirty_ = true;
            const std::array<size_t, 4> sources{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                                nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales};
            if (eff_wave_store.CacheSlots() < 2 * static_cast<size_t>(wave_experts)) {
              for (int r = 0; r < count; ++r) {
                const int32_t exp_id = static_cast<int32_t>(stream_list[first + r]);
                qmoe_shared::ExpertBlockLease lease{};
                qmoe_shared::ScopedExpertLease lease_guard;
                EffectiveScoreOwner()->host_slot_table_dirty_ = true;
                ORT_RETURN_IF_NOT(lease_guard.AcquireReady(eff_wave_store, exp_id, &lease),
                                  "QMoEOffload FileExpertStore AcquireReady failed during GPU streaming.");
                lease_guard.SetDeviceReadBarrier(&SynchronizeStreamBarrier, shared.copy_stream);
                lease_guard.MarkDeviceReadsQueued();
                if (xpose_scales) {
                  CopyOrTransposeScaleBankToHost(
                      2, lease.data + sources[2],
                      wave_s1_pinned + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[2]));
                  CopyOrTransposeScaleBankToHost(
                      3, lease.data + sources[3],
                      wave_s2_pinned + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[3]));
                  for (size_t bank = 0; bank < 2; ++bank) {
                    const size_t dst = offsets[bank] + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[bank]);
                    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(shared.landing + dst, lease.data + sources[bank],
                                                         resident_bank_bytes_[bank],
                                                         cudaMemcpyHostToDevice, shared.copy_stream));
                  }
                } else {
                  for (size_t bank = 0; bank < 4; ++bank) {
                    const size_t dst = offsets[bank] + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[bank]);
                    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(shared.landing + dst, lease.data + sources[bank],
                                                         resident_bank_bytes_[bank],
                                                         cudaMemcpyHostToDevice, shared.copy_stream));
                  }
                }
                CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(shared.copy_stream));
                lease_guard.MarkDeviceReadsComplete();
                lease_guard.Release();
              }
              if (xpose_scales) {
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    shared.landing + offsets[2], wave_s1_pinned,
                    static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[2]),
                    cudaMemcpyHostToDevice, shared.copy_stream));
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    shared.landing + offsets[3], wave_s2_pinned,
                    static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[3]),
                    cudaMemcpyHostToDevice, shared.copy_stream));
              }
            } else {
              bank_leased_experts[bank_idx].resize(static_cast<size_t>(count));
              for (int r = 0; r < count; ++r) {
                bank_leased_experts[bank_idx][static_cast<size_t>(r)] = static_cast<int32_t>(stream_list[first + r]);
              }
              InlinedVector<qmoe_shared::ExpertBlockLease> wave_leases(static_cast<size_t>(count));
              if (!eff_wave_store.TryAcquireGroupCached(
                      bank_leased_experts[bank_idx].data(), static_cast<size_t>(count), wave_leases.data())) {
                EffectiveScoreOwner()->host_slot_table_dirty_ = true;
                InlinedVector<int> miss_r;
                InlinedVector<uint8_t> acq_ok(static_cast<size_t>(count), 0);
                for (int r = 0; r < count; ++r) {
                  if (eff_wave_store.TryAcquireCached(bank_leased_experts[bank_idx][r], &wave_leases[r])) {
                    acq_ok[r] = 1;
                  } else {
                    miss_r.push_back(r);
                  }
                }
                auto acq_fn = [&](ptrdiff_t idx) noexcept {
                  const int r = miss_r[static_cast<size_t>(idx)];
                  acq_ok[r] = eff_wave_store.AcquireReady(bank_leased_experts[bank_idx][r], &wave_leases[r]) ? 1 : 0;
                };
                if (miss_r.size() > 1 && unified_cpu_service_ && cpu_threads_ > 0) {
                  SharedSpinPool(cpu_threads_).ParallelFor(static_cast<ptrdiff_t>(miss_r.size()), acq_fn, 1);
                } else {
                  for (size_t i = 0; i < miss_r.size(); ++i) acq_fn(static_cast<ptrdiff_t>(i));
                }
                for (int r = 0; r < count; ++r) {
                  if (!acq_ok[r]) {
                    for (int k = 0; k < count; ++k) {
                      if (acq_ok[k]) eff_wave_store.ReleaseLease(bank_leased_experts[bank_idx][k]);
                    }
                    bank_leased_experts[bank_idx].clear();
                    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload FileExpertStore AcquireReady failed during GPU streaming.");
                  }
                }
              }
              const size_t next_wave_first = first + static_cast<size_t>(count);
              if (next_wave_first < stream_count) {
                const size_t next_wave_cnt = std::min<size_t>(wave_experts, stream_count - next_wave_first);
                InlinedVector<int32_t> pf_ids(next_wave_cnt);
                for (size_t i = 0; i < next_wave_cnt; ++i) {
                  pf_ids[i] = static_cast<int32_t>(stream_list[next_wave_first + i]);
                }
                eff_wave_store.Prefetch(pf_ids.data(), pf_ids.size(), ++EffectiveScoreOwner()->ssd_prefetch_gen_);
              }
              if (xpose_scales) {
                auto stage_ssd_scales_fn = [&](ptrdiff_t r_idx) noexcept {
                  const int r = static_cast<int>(r_idx);
                  CopyOrTransposeScaleBankToHost(
                      2, wave_leases[r].data + sources[2],
                      wave_s1_pinned + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[2]));
                  CopyOrTransposeScaleBankToHost(
                      3, wave_leases[r].data + sources[3],
                      wave_s2_pinned + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[3]));
                };
                if (count > 1 && unified_cpu_service_ && cpu_threads_ > 0) {
                  SharedSpinPool(cpu_threads_).ParallelFor(static_cast<ptrdiff_t>(count), stage_ssd_scales_fn, 1);
                } else {
                  for (int r = 0; r < count; ++r) stage_ssd_scales_fn(r);
                }
                for (int r = 0; r < count; ++r) {
                  for (size_t bank = 0; bank < 2; ++bank) {
                    const size_t dst = offsets[bank] + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[bank]);
                    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(shared.landing + dst, wave_leases[r].data + sources[bank],
                                                         resident_bank_bytes_[bank],
                                                         cudaMemcpyHostToDevice, shared.copy_stream));
                  }
                }
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    shared.landing + offsets[2], wave_s1_pinned,
                    static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[2]),
                    cudaMemcpyHostToDevice, shared.copy_stream));
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                    shared.landing + offsets[3], wave_s2_pinned,
                    static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[3]),
                    cudaMemcpyHostToDevice, shared.copy_stream));
              } else {
                for (int r = 0; r < count; ++r) {
                  for (size_t bank = 0; bank < 4; ++bank) {
                    const size_t dst = offsets[bank] + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[bank]);
                    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(shared.landing + dst, wave_leases[r].data + sources[bank],
                                                         resident_bank_bytes_[bank],
                                                         cudaMemcpyHostToDevice, shared.copy_stream));
                  }
                }
              }
            }
          } else if (stage_weights_pinned) {
            const uint8_t* fc1_w_base = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw());
            const uint8_t* fc2_w_base = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw());
            const uint8_t* fc1_s_base = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw());
            const uint8_t* fc2_s_base = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw());
            const size_t w1_bytes = resident_bank_bytes_[0];
            const size_t w2_bytes = resident_bank_bytes_[1];
            const size_t s1_bytes = resident_bank_bytes_[2];
            const size_t s2_bytes = resident_bank_bytes_[3];
            [[maybe_unused]] static const bool release_staged_pages = []() noexcept {
              const int mode = ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFILL_RELEASE_WS", -1);
              if (mode >= 0) return mode != 0;
#if defined(_WIN32)
              // Only evict streamed-only working-set pages on <48 GiB RAM hosts where cold banks exceed RAM; on
              // >=48 GiB hosts the full expert banks fit in RAM and VirtualUnlock forces costly soft-fault re-maps.
              MEMORYSTATUSEX ws_ms{};
              ws_ms.dwLength = sizeof(ws_ms);
              if (GlobalMemoryStatusEx(&ws_ms) && ws_ms.ullTotalPhys >= (48ULL << 30)) {
                return false;
              }
              return true;
#else
              return false;
#endif
            }();
            const std::vector<uint8_t>& keep_set = PrefillKeepSet();
            // Slice w1 and w2 into 128 KiB dynamic work items so fast P-cores / cached pages steal work instead of
            // spinning behind a single worker stalled on NVMe hard faults, and release working-set pages once per
            // non-kept expert only after all slices of that expert complete.
            constexpr size_t kSliceBytes = size_t{128} << 10;
            const size_t w1_slices = std::max<size_t>(1, (w1_bytes + kSliceBytes - 1) / kSliceBytes);
            const size_t w2_slices = std::max<size_t>(1, (w2_bytes + kSliceBytes - 1) / kSliceBytes);
            const size_t weight_slices = w1_slices + w2_slices;
            const size_t tasks_per_expert = weight_slices + 1;
            std::atomic<int> stack_rem[64];
            std::unique_ptr<std::atomic<int>[]> heap_rem;
            std::atomic<int>* weight_rem = stack_rem;
            if (count > 64) {
              heap_rem = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(count));
              weight_rem = heap_rem.get();
            }
            for (int r = 0; r < count; ++r) {
              weight_rem[r].store(static_cast<int>(weight_slices), std::memory_order_relaxed);
            }
            auto stage_wave_fn = [&](ptrdiff_t task_idx) noexcept {
              const int r = static_cast<int>(static_cast<size_t>(task_idx) / tasks_per_expert);
              const size_t sub = static_cast<size_t>(task_idx) % tasks_per_expert;
              const int exp_id = stream_list[first + r];
              const bool keep = !keep_set.empty() && keep_set[static_cast<size_t>(exp_id)] != 0;
              ScopedPrefillMemoryPriority low_memory_priority(keep ? PrefillKeepMemoryPriority() : PrefillMemoryPriority());
              if (sub < weight_slices) {
                if (sub < w1_slices) {
                  const size_t off = sub * kSliceBytes;
                  const size_t len = std::min(kSliceBytes, w1_bytes - off);
                  CopyToPinnedStaging(wave_w1_pinned + static_cast<size_t>(r) * w1_bytes + off,
                                      fc1_w_base + static_cast<size_t>(exp_id) * w1_bytes + off, len);
                } else {
                  const size_t off = (sub - w1_slices) * kSliceBytes;
                  const size_t len = std::min(kSliceBytes, w2_bytes - off);
                  CopyToPinnedStaging(wave_w2_pinned + static_cast<size_t>(r) * w2_bytes + off,
                                      fc2_w_base + static_cast<size_t>(exp_id) * w2_bytes + off, len);
                }
                if (weight_rem[r].fetch_sub(1, std::memory_order_acq_rel) == 1) {
#if defined(_WIN32)
                  if (release_staged_pages && !keep) {
                    static_cast<void>(VirtualUnlock(
                        const_cast<uint8_t*>(fc1_w_base + static_cast<size_t>(exp_id) * w1_bytes), w1_bytes));
                    static_cast<void>(VirtualUnlock(
                        const_cast<uint8_t*>(fc2_w_base + static_cast<size_t>(exp_id) * w2_bytes), w2_bytes));
                  }
#else
                  ORT_UNUSED_PARAMETER(keep);
#endif
                }
              } else if (xpose_scales) {
                CopyOrTransposeScaleBankToHost(
                    2, fc1_s_base + static_cast<size_t>(SafeInt<size_t>(exp_id) * s1_bytes),
                    wave_s1_pinned + static_cast<size_t>(SafeInt<size_t>(r) * s1_bytes));
                CopyOrTransposeScaleBankToHost(
                    3, fc2_s_base + static_cast<size_t>(SafeInt<size_t>(exp_id) * s2_bytes),
                    wave_s2_pinned + static_cast<size_t>(SafeInt<size_t>(r) * s2_bytes));
              } else {
                std::memcpy(wave_s1_pinned + static_cast<size_t>(r) * s1_bytes,
                            fc1_s_base + static_cast<size_t>(exp_id) * s1_bytes, s1_bytes);
                std::memcpy(wave_s2_pinned + static_cast<size_t>(r) * s2_bytes,
                            fc2_s_base + static_cast<size_t>(exp_id) * s2_bytes, s2_bytes);
              }
            };
            const ptrdiff_t total_wave_tasks =
                static_cast<ptrdiff_t>(static_cast<size_t>(count) * tasks_per_expert);
            if (unified_cpu_service_ && cpu_threads_ > 0) {
              SharedSpinPool(cpu_threads_).ParallelFor(total_wave_tasks, stage_wave_fn, 1);
            } else {
              for (ptrdiff_t t = 0; t < total_wave_tasks; ++t) stage_wave_fn(t);
            }
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                shared.landing + offsets[0], wave_w1_pinned,
                static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[0]),
                cudaMemcpyHostToDevice, shared.copy_stream));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                shared.landing + offsets[1], wave_w2_pinned,
                static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[1]),
                cudaMemcpyHostToDevice, shared.copy_stream));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                shared.landing + offsets[2], wave_s1_pinned,
                static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[2]),
                cudaMemcpyHostToDevice, shared.copy_stream));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                shared.landing + offsets[3], wave_s2_pinned,
                static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[3]),
                cudaMemcpyHostToDevice, shared.copy_stream));
          } else if (xpose_scales) {
            const uint8_t* fc1_w_base = static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw());
            const uint8_t* fc2_w_base = static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw());
            const uint8_t* fc1_s_base = static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw());
            const uint8_t* fc2_s_base = static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw());
            auto stage_scales_fn = [&](ptrdiff_t r_idx) noexcept {
              const int r = static_cast<int>(r_idx);
              const int exp_id = stream_list[first + r];
              CopyOrTransposeScaleBankToHost(
                  2, fc1_s_base + static_cast<size_t>(SafeInt<size_t>(exp_id) * resident_bank_bytes_[2]),
                  wave_s1_pinned + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[2]));
              CopyOrTransposeScaleBankToHost(
                  3, fc2_s_base + static_cast<size_t>(SafeInt<size_t>(exp_id) * resident_bank_bytes_[3]),
                  wave_s2_pinned + static_cast<size_t>(SafeInt<size_t>(r) * resident_bank_bytes_[3]));
            };
            if (count > 1 && unified_cpu_service_ && cpu_threads_ > 0) {
              SharedSpinPool(cpu_threads_).ParallelFor(static_cast<ptrdiff_t>(count), stage_scales_fn, 1);
            } else {
              for (int r = 0; r < count; ++r) stage_scales_fn(r);
            }
            for (int begin = 0; begin < count;) {
              int end = begin + 1;
              while (end < count && stream_list[first + end] == stream_list[first + end - 1] + 1) ++end;
              const int run_len = end - begin;
              const int first_exp = stream_list[first + begin];
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                  shared.landing + offsets[0] + static_cast<size_t>(SafeInt<size_t>(begin) * resident_bank_bytes_[0]),
                  fc1_w_base + static_cast<size_t>(SafeInt<size_t>(first_exp) * resident_bank_bytes_[0]),
                  static_cast<size_t>(SafeInt<size_t>(run_len) * resident_bank_bytes_[0]),
                  cudaMemcpyHostToDevice, shared.copy_stream));
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                  shared.landing + offsets[1] + static_cast<size_t>(SafeInt<size_t>(begin) * resident_bank_bytes_[1]),
                  fc2_w_base + static_cast<size_t>(SafeInt<size_t>(first_exp) * resident_bank_bytes_[1]),
                  static_cast<size_t>(SafeInt<size_t>(run_len) * resident_bank_bytes_[1]),
                  cudaMemcpyHostToDevice, shared.copy_stream));
              begin = end;
            }
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                shared.landing + offsets[2], wave_s1_pinned,
                static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[2]),
                cudaMemcpyHostToDevice, shared.copy_stream));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                shared.landing + offsets[3], wave_s2_pinned,
                static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[3]),
                cudaMemcpyHostToDevice, shared.copy_stream));
          } else {
            const uint8_t* bank_bases[4] = {
                static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
                static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
                static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
                static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw())};
            for (int begin = 0; begin < count;) {
              int end = begin + 1;
              while (end < count && stream_list[first + end] == stream_list[first + end - 1] + 1) ++end;
              const int run_len = end - begin;
              const int first_exp = stream_list[first + begin];
              for (size_t bank = 0; bank < 4; ++bank) {
                const size_t dst = offsets[bank] + SafeInt<size_t>(begin) * resident_bank_bytes_[bank];
                const size_t src = SafeInt<size_t>(first_exp) * resident_bank_bytes_[bank];
                const size_t copy_bytes = SafeInt<size_t>(run_len) * resident_bank_bytes_[bank];
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(shared.landing + dst, bank_bases[bank] + src, copy_bytes,
                                                     cudaMemcpyHostToDevice, shared.copy_stream));
              }
              begin = end;
            }
          }
          if (nvfp4_fc1_b_ && stream_fc1_bias_slab_[bank_idx]) {
            const size_t bias_row_bytes = static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(uint16_t));
            for (int r = 0; r < count; ++r) {
              const int exp_id = stream_list[first + r];
              const uint8_t* src_b =
                  static_cast<const uint8_t*>(nvfp4_fc1_b_->DataRaw()) +
                  static_cast<size_t>(SafeInt<size_t>(exp_id) * bias_row_bytes);
              uint8_t* dst_b =
                  stream_fc1_bias_slab_[bank_idx].get() + static_cast<size_t>(SafeInt<size_t>(r) * bias_row_bytes);
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                  dst_b, src_b, bias_row_bytes, cudaMemcpyHostToDevice, shared.copy_stream));
            }
          }
          static_cast<void>(cudaStreamQuery(shared.copy_stream));
        } else if (la_active && (device_ready || la_wave_ready(first, count))) {
          ORT_RETURN_IF_ERROR(stream_lookahead_->CopyWave(la_slots, landing, offsets, shared.copy_stream));
          static_cast<void>(cudaStreamQuery(shared.copy_stream));
          ++la_waves;
        } else if (nvfp4_mode_ && fp4_stage_eligible && stage_weights_pinned) {
          // Wait until the DMA that last read this pinned staging slot has completed before overwriting it.
          if (wave >= 2) {
            CUDA_RETURN_IF_ERROR(cudaEventSynchronize(shared.copy_done[wave - 2]));
          }
          if (stage_weight_banks == 1 && wave >= 1) {
            CUDA_RETURN_IF_ERROR(cudaEventSynchronize(shared.copy_done[wave - 1]));
          }
          const std::array<size_t, 6> spans{
              static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[0]),
              static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[1]),
              static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[2]),
              static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[3]),
              static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[4]),
              static_cast<size_t>(SafeInt<size_t>(wave_experts) * resident_bank_bytes_[5])};
          const int w_bank_idx = (stage_weight_banks == 2) ? bank_idx : 0;
          std::array<uint8_t*, 6> staged{};
          staged[0] = pinned_base + wave_stage_offset + static_cast<size_t>(w_bank_idx) * (spans[0] + spans[1]);
          staged[1] = staged[0] + spans[0];
          staged[2] = pinned_base + wave_stage_offset + static_cast<size_t>(stage_weight_banks) * (spans[0] + spans[1]) +
                      static_cast<size_t>(bank_idx) * (spans[2] + spans[3]);
          staged[3] = staged[2] + spans[2];
          staged[4] = pinned_base + wave_stage_offset + static_cast<size_t>(stage_weight_banks) * (spans[0] + spans[1]) +
                      2 * (spans[2] + spans[3]) + static_cast<size_t>(bank_idx) * (spans[4] + spans[5]);
          staged[5] = staged[4] + spans[4];
          const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
          const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
          const std::array<const uint8_t*, 6> bank_bases{
              static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
              static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
              static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
              static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()),
              reinterpret_cast<const uint8_t*>(fc1_g_base),
              reinterpret_cast<const uint8_t*>(fc2_g_base)};
          // Slice the weight banks into 128 KiB work items so the host copy is spread across the service threads.
          constexpr size_t kSliceBytes = size_t{128} << 10;
          const size_t w1_slices = std::max<size_t>(1, (resident_bank_bytes_[0] + kSliceBytes - 1) / kSliceBytes);
          const size_t w2_slices = std::max<size_t>(1, (resident_bank_bytes_[1] + kSliceBytes - 1) / kSliceBytes);
          const size_t tasks_per_expert = w1_slices + w2_slices + 1;
          auto stage_fp4_fn = [&](ptrdiff_t task_idx) noexcept {
            const int r = static_cast<int>(static_cast<size_t>(task_idx) / tasks_per_expert);
            const size_t sub = static_cast<size_t>(task_idx) % tasks_per_expert;
            const size_t exp_id = static_cast<size_t>(stream_list[first + r]);
            if (sub < w1_slices + w2_slices) {
              const size_t bank = sub < w1_slices ? 0 : 1;
              const size_t bytes = resident_bank_bytes_[bank];
              const size_t off = (bank == 0 ? sub : sub - w1_slices) * kSliceBytes;
              const size_t len = std::min(kSliceBytes, bytes - off);
              CopyToPinnedStaging(staged[bank] + static_cast<size_t>(r) * bytes + off,
                                  bank_bases[bank] + exp_id * bytes + off, len);
            } else {
              for (size_t bank = 2; bank < 6; ++bank) {
                const size_t bytes = resident_bank_bytes_[bank];
                std::memcpy(staged[bank] + static_cast<size_t>(r) * bytes, bank_bases[bank] + exp_id * bytes, bytes);
              }
            }
          };
          const ptrdiff_t total_tasks = static_cast<ptrdiff_t>(static_cast<size_t>(count) * tasks_per_expert);
          if (unified_cpu_service_ && cpu_threads_ > 0) {
            SharedSpinPool(cpu_threads_).ParallelFor(total_tasks, stage_fp4_fn, 1);
          } else {
            for (ptrdiff_t t = 0; t < total_tasks; ++t) stage_fp4_fn(t);
          }
          for (size_t bank = 0; bank < 6; ++bank) {
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                shared.landing + offsets[bank], staged[bank],
                static_cast<size_t>(SafeInt<size_t>(count) * resident_bank_bytes_[bank]),
                cudaMemcpyHostToDevice, shared.copy_stream));
          }
          static_cast<void>(cudaStreamQuery(shared.copy_stream));
        } else if (nvfp4_mode_) {
          for (int begin = 0; begin < count;) {
            int end = begin + 1;
            while (end < count && stream_list[first + end] == stream_list[first + end - 1] + 1) ++end;
            const int run_len = end - begin;
            const int first_exp = stream_list[first + begin];
            if (expert_blocks_) {
              const uint8_t* blocks = expert_blocks_->Data<uint8_t>();
              const std::array<size_t, 6> sources{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                                  nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales,
                                                  nvfp4_layout_.fc1_global_scale, nvfp4_layout_.fc2_global_scale};
              for (size_t bank = 0; bank < 6; ++bank) {
                const size_t dst = offsets[bank] + SafeInt<size_t>(begin) * resident_bank_bytes_[bank];
                const size_t src = SafeInt<size_t>(first_exp) * nvfp4_layout_.stride + sources[bank];
                CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(shared.landing + dst, resident_bank_bytes_[bank],
                                                       blocks + src, nvfp4_layout_.stride,
                                                       resident_bank_bytes_[bank], static_cast<size_t>(run_len),
                                                       cudaMemcpyHostToDevice, shared.copy_stream));
              }
            } else if (eff_wave_bounded_cache) {
              const std::array<size_t, 6> sources{nvfp4_layout_.fc1_weights, nvfp4_layout_.fc2_weights,
                                                  nvfp4_layout_.fc1_scales, nvfp4_layout_.fc2_scales,
                                                  nvfp4_layout_.fc1_global_scale, nvfp4_layout_.fc2_global_scale};
              for (int r = 0; r < run_len; ++r) {
                const int exp_id = first_exp + r;
                qmoe_shared::ExpertBlockLease lease{};
                qmoe_shared::ScopedExpertLease lease_guard;
                EffectiveScoreOwner()->host_slot_table_dirty_ = true;
                ORT_RETURN_IF_NOT(lease_guard.AcquireReady(eff_wave_store, exp_id, &lease),
                                  "QMoEOffload FileExpertStore AcquireReady failed during GPU streaming.");
                lease_guard.SetDeviceReadBarrier(&SynchronizeStreamBarrier, shared.copy_stream);
                lease_guard.MarkDeviceReadsQueued();
                for (size_t bank = 0; bank < 6; ++bank) {
                  const size_t dst = offsets[bank] + SafeInt<size_t>(begin + r) * resident_bank_bytes_[bank];
                  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(shared.landing + dst, lease.data + sources[bank],
                                                       resident_bank_bytes_[bank],
                                                       cudaMemcpyHostToDevice, shared.copy_stream));
                }
                CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(shared.copy_stream));
                lease_guard.MarkDeviceReadsComplete();
                lease_guard.Release();
              }
            } else {
              const float* fc1_g_base = nvfp4_fc1_g_ ? nvfp4_fc1_g_->Data<float>() : default_global_scales_.data();
              const float* fc2_g_base = nvfp4_fc2_g_ ? nvfp4_fc2_g_->Data<float>() : default_global_scales_.data();
              const uint8_t* bank_bases[6] = {
                  static_cast<const uint8_t*>(nvfp4_fc1_w_->DataRaw()),
                  static_cast<const uint8_t*>(nvfp4_fc2_w_->DataRaw()),
                  static_cast<const uint8_t*>(nvfp4_fc1_s_->DataRaw()),
                  static_cast<const uint8_t*>(nvfp4_fc2_s_->DataRaw()),
                  reinterpret_cast<const uint8_t*>(fc1_g_base),
                  reinterpret_cast<const uint8_t*>(fc2_g_base)};
              for (size_t bank = 0; bank < 6; ++bank) {
                const size_t dst = offsets[bank] + SafeInt<size_t>(begin) * resident_bank_bytes_[bank];
                const size_t src = SafeInt<size_t>(first_exp) * resident_bank_bytes_[bank];
                const size_t copy_bytes = SafeInt<size_t>(run_len) * resident_bank_bytes_[bank];
                CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(shared.landing + dst, bank_bases[bank] + src, copy_bytes,
                                                     cudaMemcpyHostToDevice, shared.copy_stream));
              }
            }
            if (nvfp4_fc1_b_ && stream_fc1_bias_slab_[bank_idx]) {
              const size_t bias_row_bytes = static_cast<size_t>(SafeInt<size_t>(2) * inter_size_ * sizeof(uint16_t));
              const uint8_t* src_b =
                  static_cast<const uint8_t*>(nvfp4_fc1_b_->DataRaw()) +
                  static_cast<size_t>(SafeInt<size_t>(first_exp) * bias_row_bytes);
              uint8_t* dst_b =
                  stream_fc1_bias_slab_[bank_idx].get() + static_cast<size_t>(SafeInt<size_t>(begin) * bias_row_bytes);
              CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
                  dst_b, src_b, static_cast<size_t>(SafeInt<size_t>(run_len) * bias_row_bytes),
                  cudaMemcpyHostToDevice, shared.copy_stream));
            }
            begin = end;
          }
        } else {
          const std::array<size_t, 5> sources{shared_layout_.fc1_weights, shared_layout_.fc2_weights,
                                              shared_layout_.fc1_scales, shared_layout_.fc2_scales, shared_layout_.fc1_bias};
          const uint8_t* const blocks = expert_blocks_->Data<uint8_t>();
          for (int begin = 0; begin < count;) {
            int end = begin + 1;
            while (end < count && stream_list[first + end] == stream_list[first + end - 1] + 1) ++end;
            for (size_t bank = 0; bank < sources.size(); ++bank) {
              const size_t destination = offsets[bank] + SafeInt<size_t>(begin) * resident_bank_bytes_[bank];
              const size_t source = SafeInt<size_t>(stream_list[first + begin]) * shared_layout_.stride + sources[bank];
              CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(shared.landing + destination, resident_bank_bytes_[bank], blocks + source,
                                                     shared_layout_.stride, resident_bank_bytes_[bank],
                                                     static_cast<size_t>(end - begin), cudaMemcpyHostToDevice,
                                                     shared.copy_stream));
            }
            begin = end;
          }
        }

        CUDA_RETURN_IF_ERROR(cudaEventRecord(shared.copy_done[wave], shared.copy_stream));
        if (!direct) {
          CUDA_RETURN_IF_ERROR(cudaEventRecord(shared.landing_ready[bank_idx], shared.copy_stream));
          ++shared.bank_generation[bank_idx];
        }

        size_t wave_routes = 0;
        for (int local = 0; local < count; ++local) {
          for (const int route : expert_routes[stream_list[first + local]]) {
            host_stream_ids[meta_offset + wave_routes] = route;
            host_stream_compact[meta_offset + wave_routes] = direct ? la_slots[local] - la_slots.front() : local;
            ++wave_routes;
          }
        }
        const int wave_route_cnt = static_cast<int>(wave_routes);
        const size_t metadata_bytes = SafeInt<size_t>(wave_route_cnt) * sizeof(int);
        if (!direct) CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, shared.copy_done[wave], 0));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(stream_ids + meta_offset, host_stream_ids + meta_offset, metadata_bytes,
                                             cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(stream_compact + meta_offset, host_stream_compact + meta_offset, metadata_bytes,
                                             cudaMemcpyHostToDevice, stream));
        for (int w_off = 0; w_off < wave_route_cnt; w_off += wave_route_slots) {
          const int chunk_w_routes = std::min(wave_route_slots, wave_route_cnt - w_off);
          const int compute_rows = nvfp4_mode_ ? chunk_w_routes : std::max(chunk_w_routes, kGroupedMoeMinRows);
          if (compute_rows > chunk_w_routes) {
            for (int row = chunk_w_routes; row < compute_rows; ++row) {
              host_stream_ids[meta_offset + w_off + row] = host_stream_ids[meta_offset + w_off];
              host_stream_compact[meta_offset + w_off + row] = host_stream_compact[meta_offset + w_off];
            }
            const size_t pad_meta_bytes = SafeInt<size_t>(compute_rows) * sizeof(int);
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(stream_ids + meta_offset + w_off, host_stream_ids + meta_offset + w_off,
                                                 pad_meta_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(stream_compact + meta_offset + w_off, host_stream_compact + meta_offset + w_off,
                                                 pad_meta_bytes, cudaMemcpyHostToDevice, stream));
          }
          if (is_bf16_) {
            CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
                reinterpret_cast<const __nv_bfloat16*>(input->DataRaw()) + activation_start,
                stream_ids + meta_offset + w_off, reinterpret_cast<__nv_bfloat16*>(gathered), compute_rows, hidden_size_,
                static_cast<int>(k_), stream));
          } else {
            CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(
                reinterpret_cast<const half*>(input->DataRaw()) + activation_start,
                stream_ids + meta_offset + w_off, reinterpret_cast<half*>(gathered), compute_rows, hidden_size_,
                static_cast<int>(k_), stream));
          }
          if (nvfp4_mode_) {
            ORT_RETURN_IF_ERROR(launch_nvfp4_gemv_pair(
                gathered, landing, offsets,
                stream_fc1_bias_slab_[bank_idx] ? stream_fc1_bias_slab_[bank_idx].get() : nullptr,
                stream_compact + meta_offset + w_off, stream_ids + meta_offset + w_off, weight_slots, compute_rows, wave_output, true,
                host_stream_compact + meta_offset + w_off));
          } else {
            const auto wave_quantization = ck::QuantParams::GroupWise(32, landing + offsets[2], landing + offsets[3]);
            runner_->runMoe(reinterpret_cast<half*>(gathered), nullptr, stream_compact + meta_offset + w_off, unit_scales,
                            landing + offsets[0], reinterpret_cast<const void*>(landing + offsets[4]), activation_type_,
                            landing + offsets[1], nullptr, wave_quantization, compute_rows, hidden_size_, inter_size_,
                            count, 1, workspace, reinterpret_cast<half*>(wave_output), permutation, parallelism, runner_activation, {}, stream);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());
          }
          if (is_bf16_) {
            CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
                reinterpret_cast<const __nv_bfloat16*>(wave_output), stream_ids + meta_offset + w_off,
                reinterpret_cast<__nv_bfloat16*>(contributions), chunk_w_routes, hidden_size_,
                tile_rows, static_cast<int>(k_), stream));
          } else {
            CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
                reinterpret_cast<const half*>(wave_output), stream_ids + meta_offset + w_off,
                reinterpret_cast<half*>(contributions), chunk_w_routes, hidden_size_,
                tile_rows, static_cast<int>(k_), stream));
          }
        }
        if (unrecorded_direct_read) {
          ORT_RETURN_IF_ERROR(stream_lookahead_->RecordComputeRead(stream));
          unrecorded_direct_read = false;
        }
        CUDA_RETURN_IF_ERROR(cudaEventRecord(shared.gemm_done[wave], stream));
        CUDA_RETURN_IF_ERROR(cudaEventRecord(shared.last_gemm_done[bank_idx], stream));
        shared.bank_has_gemm[bank_idx] = true;
        ORT_RETURN_IF_ERROR(run_hit_chunks(1));
        meta_offset += std::max(wave_route_cnt, nvfp4_mode_ ? wave_route_cnt : kGroupedMoeMinRows);
        tile_stream_routes += wave_routes;
        if (!cpu_tail_executed && (stage_weight_banks == 1 ? (wave == 0) : (wave == 1 || waves == 1))) {
          if (!bank_leased_experts[0].empty() || !bank_leased_experts[1].empty()) {
            CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(shared.copy_stream));
            release_bank_leases(0);
            release_bank_leases(1);
          } else {
            static_cast<void>(cudaStreamQuery(shared.copy_stream));
          }
          static_cast<void>(cudaStreamQuery(stream));
          run_cpu_tail_experts();
        }
      }
      if (!bank_leased_experts[0].empty() || !bank_leased_experts[1].empty()) {
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(shared.copy_stream));
        release_bank_leases(0);
        release_bank_leases(1);
      }
      ++stream_tiles_;
      stream_experts_ += stream_count;
      stream_routes_ += tile_stream_routes;
      stream_waves_ += static_cast<uint64_t>(waves);
      const uint64_t accounted = static_cast<uint64_t>(hits.size()) + tile_stream_routes;
      stream_cpu_routes_ += active_tile_routes > accounted ? (active_tile_routes - accounted) : 0;
    }

    ORT_RETURN_IF_ERROR(run_hit_chunks(std::numeric_limits<int>::max()));
    run_cpu_tail_experts();
    if (resident || streaming) {
      if (cpu_rows_written > 0) {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(cpu_ids, host_cpu_ids, SafeInt<size_t>(cpu_rows_written) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(cpu_rows, host_result, SafeInt<size_t>(cpu_rows_written) * hidden_size_ * elem_size, cudaMemcpyHostToDevice, stream));
        if (is_bf16_) {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
              reinterpret_cast<const __nv_bfloat16*>(cpu_rows), cpu_ids,
              reinterpret_cast<__nv_bfloat16*>(contributions), cpu_rows_written, hidden_size_, tile_rows, static_cast<int>(k_), stream));
        } else {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatter(
              reinterpret_cast<const half*>(cpu_rows), cpu_ids,
              reinterpret_cast<half*>(contributions), cpu_rows_written, hidden_size_, tile_rows, static_cast<int>(k_), stream));
        }
      }
    } else {
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(contributions, host_result, SafeInt<size_t>(routes) * hidden_size_ * elem_size, cudaMemcpyHostToDevice, stream));
    }

    const void* finalize_bias_gpu_ptr = int3_bank_mode_ ? nullptr : bias_gpu_ptr;
    if (finalize_bias_gpu_ptr) {
      if (is_bf16_) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
            reinterpret_cast<const __nv_bfloat16*>(finalize_bias_gpu_ptr), indices, identity,
            reinterpret_cast<__nv_bfloat16*>(route_bias), routes, hidden_size_, num_experts_, stream));
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
            reinterpret_cast<const half*>(finalize_bias_gpu_ptr), indices, identity,
            reinterpret_cast<half*>(route_bias), routes, hidden_size_, num_experts_, stream));
      }
    }
    if (peer_has_work) {
      // Peer partials stay FP32 and are folded into the primary finalize, so the output is rounded once.
      QMoEPeerPartials peer_partials{};
      std::array<size_t, kQMoEMaxPeerPartials> consumed_peers{};
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        if (!peer_job_posted[p] || peer_engs[p] == nullptr) continue;
        peer_job_posted[p] = false;
        ORT_RETURN_IF_ERROR(peer_engs[p]->Wait());
        CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, peer_engs[p]->done_event, 0));
        ORT_RETURN_IF_NOT(peer_partials.count < kQMoEMaxPeerPartials, "Too many QMoE peer partials.");
        consumed_peers[static_cast<size_t>(peer_partials.count)] = p;
        peer_partials.ptr[peer_partials.count++] = static_cast<const float*>(peer_engs[p]->d_tile_out_on_primary);
      }
      if (is_bf16_) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEPrefillFinalizeSparseRoutes(
            reinterpret_cast<const __nv_bfloat16*>(contributions),
            finalize_bias_gpu_ptr ? reinterpret_cast<const __nv_bfloat16*>(route_bias) : nullptr,
            scales, reinterpret_cast<__nv_bfloat16*>(output->MutableDataRaw()) + activation_start,
            tile_rows, hidden_size_, static_cast<int>(k_), stream, &peer_partials));
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoEPrefillFinalizeSparseRoutes(
            reinterpret_cast<const half*>(contributions),
            finalize_bias_gpu_ptr ? reinterpret_cast<const half*>(route_bias) : nullptr,
            scales, reinterpret_cast<half*>(output->MutableDataRaw()) + activation_start,
            tile_rows, hidden_size_, static_cast<int>(k_), stream, &peer_partials));
      }
      for (int i = 0; i < peer_partials.count; ++i) {
        auto* eng = peer_engs[consumed_peers[static_cast<size_t>(i)]];
        CUDA_RETURN_IF_ERROR(cudaEventRecord(eng->primary_consumed_event, stream));
        eng->primary_consumed_recorded = true;
      }
    } else if (is_bf16_) {
      ck::finalizeMoeRoutingKernelLauncher<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
          reinterpret_cast<const __nv_bfloat16*>(contributions),
          reinterpret_cast<__nv_bfloat16*>(output->MutableDataRaw()) + activation_start,
          finalize_bias_gpu_ptr ? reinterpret_cast<const __nv_bfloat16*>(route_bias) : nullptr,
          scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
          static_cast<int>(k_), routes, parallelism, false, stream);
    } else {
      ck::finalizeMoeRoutingKernelLauncher<half, half, half>(
          reinterpret_cast<const half*>(contributions),
          reinterpret_cast<half*>(output->MutableDataRaw()) + activation_start,
          finalize_bias_gpu_ptr ? reinterpret_cast<const half*>(route_bias) : nullptr,
          scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
          static_cast<int>(k_), routes, parallelism, false, stream);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    CUDA_RETURN_IF_ERROR(drain.Synchronize());

    if (!shared_primary_cache_ && resident_slots_ > 0) {
      // A warm-up run only skips the scoring and the selection of new promotions; a slot table that is already dirty
      // is still uploaded and the drain still completes.
      if (!in_warmup) {
        last_cold_routes_ = expert_routes;
        sync_routes_pending_ = true;
        if (!resident_phase_scores_ && !continuous_decay_) {
          routes_since_decay_ += routes;
          const int sync_half_life = (tile_rows > async_max_tokens_) ? std::max(resident_decay_routes_, 32768)
                                                                     : resident_decay_routes_;
          if (routes_since_decay_ >= sync_half_life) {
            for (auto& score : expert_score_) score *= 0.5f;
            routes_since_decay_ = 0;
          }
        }
        ORT_RETURN_IF_ERROR(PromoteResident(stream, expert_routes, streaming ? stream_promotions_ : 0,
                                            streaming ? stream_list.data() : nullptr,
                                            streaming ? static_cast<int>(stream_list.size()) : 0,
                                            wave_experts == stream_wave_));
      }
      if (slot_table_dirty_) {
        int* dst_table = CurrentSlotTableDev();
        if (owned_layer_cache_) {
          std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
          owned_layer_cache_->slot_table_dev_ptr = dst_table;
        }
        const int* src_table = expert_slot_.data();
        if (decode_state_ && decode_state_->pinned_slot_table) {
          std::memcpy(decode_state_->pinned_slot_table, expert_slot_.data(),
                      SafeInt<size_t>(num_experts_) * sizeof(int));
          src_table = decode_state_->pinned_slot_table;
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(dst_table, src_table,
                                             SafeInt<size_t>(num_experts_) * sizeof(int), cudaMemcpyHostToDevice, stream));
        slot_table_dirty_ = false;
      }
      if (!streaming || !stream_promotion_reuse_) {
        CUDA_RETURN_IF_ERROR(drain.Synchronize());
      }
    }
    start += tile_rows;
  }

  if (la_active) {
    if (resident_log_) {
      std::fprintf(stderr,
                   "QMoEOffload lookahead layer=%lld waves=%d prestaged=%d wait_ms=%.2f device=%d direct=%d posted=%d "
                   "streamed=%zu skipped=%d\n",
                   static_cast<long long>(layer_index_), la_total_waves, la_waves,
                   static_cast<double>(la_wait_ns) * 1e-6, stream_lookahead_->IsDeviceJob(), la_direct_waves,
                   stream_lookahead_->JobExperts(), stream_list.size(), stream_lookahead_->SkippedExperts());
    }
  }
  // Prestage the next layer's experts while the layers in between run. The device buffer is borrowed from the expert
  // caches by the first large enough call of a prefill.
  if (la_post) {
    BorrowStreamLookahead(/*lend=*/rows >= StreamLookaheadDeviceMinRows());
    PostStreamLookahead(stream_shared_->copy_stream);
  }

  if (stage_obs_until_run_end) {
    auto inv_rec = std::make_shared<onnxruntime::cuda::QMoEInvocationRecord>();
    inv_rec->layer_index = layer_index_;
    inv_rec->node_name = Info().node().Name();
    inv_rec->main_stream = stream;
    inv_rec->has_main_stream = true;
    if (!in_warmup) {
      inv_rec->commit_observation = [this, staged = std::move(staged_sync_routes), obs_phase_rows,
                                     obs_phase_expert_rows]() mutable {
        const QMoEOffload* score_owner = EffectiveScoreOwner();
        for (const auto& r : staged) {
          score_owner->RecordResidentRoute(r.phase, r.expert, r.hit);
        }
        score_owner->CommitInvocationObservation(obs_phase_rows, obs_phase_expert_rows);
        ReturnStagedRouteBuffer(std::move(staged));
      };
    }
    session_controller_->RegisterInvocation(std::move(inv_rec));
  } else if (!in_warmup) {
    EffectiveScoreOwner()->CommitInvocationObservation(obs_phase_rows, obs_phase_expert_rows);
  }
  if (!final_device_done_) {
    CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&final_device_done_, cudaEventDisableTiming));
  }
  CUDA_RETURN_IF_ERROR(cudaEventRecord(final_device_done_, stream));
  final_device_done_recorded_.store(true, std::memory_order_release);
  CUDA_RETURN_IF_ERROR(drain.Wait());
  return Status::OK();
}

void QMoEOffload::RunAsyncCpu(AsyncTile& tile) const {
  const bool in_warmup = IsInQMoEWarmup(session_controller_.get());
  const bool timed = cpu_timing_ && !in_warmup && tile.tile_rows <= std::max(4, async_max_tokens_);
  const auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (timed) {
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();
    const int64_t previous = g_last_end_ns.load();
    if (previous > 0) {
      const int64_t gap = now_ns - previous;
      (gap < 5'000'000 ? g_gap_in_ns : g_gap_out_ns).fetch_add(static_cast<uint64_t>(gap));
      (gap < 5'000'000 ? g_gap_in_n : g_gap_out_n).fetch_add(1);
      if (layer_index_ == 0 && gap < 50'000'000) {
        const int64_t s0 = g_step_start_ns.load(std::memory_order_relaxed);
        const int64_t s1 = g_step_end_ns.load(std::memory_order_relaxed);
        if (s0 >= previous && s1 >= s0 && now_ns >= s1) {
          g_t1_ns.fetch_add(static_cast<uint64_t>(s0 - previous));
          g_t2_ns.fetch_add(static_cast<uint64_t>(s1 - s0));
          g_t3_ns.fetch_add(static_cast<uint64_t>(now_ns - s1));
          g_inter_n.fetch_add(1);
        }
      }
    }
  }
  auto& work = *async_work_;
  for (auto& assignments : work.expert_routes) assignments.clear();
  bool valid = true;
  std::string err_msg;
  std::array<int, 5> obs_phase_rows{};
  std::array<std::vector<int>, 5> obs_phase_expert_rows{};

  // Pass 1: Validate all token phases and routed expert indices before mutating any state or statistics.
  for (int token = 0; token < tile.tile_rows && valid; ++token) {
    const int token_phase = tile.has_phases ? static_cast<int>(tile.host_phases[token]) : 1;
    if (token_phase < 0 || token_phase >= 5) {
      valid = false;
      err_msg = "Invalid token_phase=" + std::to_string(token_phase) + " at token " + std::to_string(token);
      break;
    }
    for (int rank = 0; rank < k_ && valid; ++rank) {
      const int route = token * static_cast<int>(k_) + rank;
      const int expert = tile.host_indices[route];
      if (expert == -2) continue;
      valid = expert >= 0 && expert < num_experts_;
      if (!valid) {
        err_msg = "Out-of-range expert=" + std::to_string(expert) + " at route " + std::to_string(route);
        break;
      }
      for (int previous = 0; valid && previous < rank; ++previous) {
        valid = tile.host_indices[token * static_cast<int>(k_) + previous] != expert;
      }
      if (!valid) {
        err_msg = "Duplicate routed expert=" + std::to_string(expert) + " at token " + std::to_string(token);
        break;
      }
    }
  }
  if (!valid) {
    async_error_message_ = err_msg;
    async_failed_.store(true, std::memory_order_release);
    if (tile.invocation) tile.invocation->MarkFailed(err_msg);
    return;
  }

  // Pass 2: Record validated routes and classify cold misses on the callback thread (overlapped with GPU GEMV).
  const QMoEOffload* score_owner = EffectiveScoreOwner();
  const auto& eff_expert_slot = EffectiveExpertSlot();
  const bool has_eff_resident = (resident_slots_ > 0 && static_cast<int>(eff_expert_slot.size()) >= num_experts_);
  const bool track_resident_scores =
      (has_eff_resident && score_owner->resident_slots_ > 0 && score_owner->resident_promotions_ > 0 && !in_warmup);
  const bool stage_obs = (tile.staged_for_run_end && tile.invocation != nullptr);
  struct StagedAsyncRouteObs {
    int phase;
    int expert;
    bool hit;
    float weight;
  };
  std::vector<StagedAsyncRouteObs> staged_routes;
  if (track_resident_scores) {
    std::fill(work.expert_invocation_rows.begin(), work.expert_invocation_rows.end(), uint8_t{0});
    if (stage_obs) {
      staged_routes.reserve(static_cast<size_t>(tile.tile_rows) * static_cast<size_t>(k_));
    }
  }
  uint64_t active_decode_routes = 0;
  for (int token = 0; token < tile.tile_rows; ++token) {
    bool token_active = false;
    for (int rank = 0; rank < k_; ++rank) {
      if (tile.host_indices[token * static_cast<int>(k_) + rank] != -2) {
        token_active = true;
        break;
      }
    }
    if (!token_active) continue;
    const int token_phase = tile.has_phases ? static_cast<int>(tile.host_phases[token]) : 1;
    if (tile.counts) ++tile.counts[token_phase];
    if (track_resident_scores) ++obs_phase_rows[token_phase];
    for (int rank = 0; rank < k_; ++rank) {
      const int route = token * static_cast<int>(k_) + rank;
      const int expert = tile.host_indices[route];
      if (expert == -2) continue;
      ++active_decode_routes;
      const size_t statistic = static_cast<size_t>(token_phase) * num_experts_ + expert;
      if (tile.route_rows) ++tile.route_rows[statistic];
      if (tile.route_calls) tile.route_calls[statistic] = 1;
      if (has_eff_resident) {
        const bool on_primary_gpu = (eff_expert_slot[expert] >= 0);
        const bool on_peer_gpu = (!on_primary_gpu && !peer_expert_slot_.empty() && peer_expert_slot_[expert] >= 0);
        const bool is_hit = on_primary_gpu || on_peer_gpu;
        if (track_resident_scores) {
          const uint8_t prev_rows = work.expert_invocation_rows[expert]++;
          const float weight = (prev_rows == 0) ? 1.0f : score_owner->marginal_row_weight_;
          if (stage_obs) {
            staged_routes.push_back({token_phase, expert, is_hit, weight});
          } else {
            std::lock_guard<std::mutex> score_lk(score_owner->score_mutex_);
            score_owner->RecordResidentRoute(token_phase, expert, is_hit, weight);
          }
        }
        if (is_hit) {
          continue;
        }
      }
      work.expert_routes[expert].push_back(route);
    }
  }
  const int threads = cpu_threads_;
  std::chrono::steady_clock::time_point classified;
  if (timed) {
    classified = std::chrono::steady_clock::now();
    uint64_t cold_routes = 0;
    uint64_t cold_experts = 0;
    for (const auto& assignments : work.expert_routes) {
      cold_routes += assignments.size();
      cold_experts += assignments.empty() ? 0 : 1;
    }
    ++timing_calls_;
    timing_routes_ += active_decode_routes;
    timing_cold_routes_ += cold_routes;
    timing_cold_experts_ += cold_experts;
  }
  if (tile.timing) tile.timing->Record(tile.trace_call, qmoe::CallbackEvent::ColdExpertsBegin);
  auto pool_runner = [this, threads](ptrdiff_t count, auto& function) {
    SharedSpinPool(threads).ParallelFor(count, function, pool_task_batch_);
  };
  if (is_bf16_) {
    std::lock_guard<std::mutex> score_lk(score_mutex_);
    RunColdExperts(work, group_calls_, static_cast<const BFloat16*>(tile.host_input), tile.tile_rows,
                   static_cast<BFloat16*>(tile.host_result), nullptr, false, pool_runner, nullptr, true);
  } else {
    std::lock_guard<std::mutex> score_lk(score_mutex_);
    RunColdExperts(work, group_calls_, static_cast<const MLFloat16*>(tile.host_input), tile.tile_rows,
                   static_cast<MLFloat16*>(tile.host_result), nullptr, false, pool_runner, nullptr, true);
  }
  if (tile.timing) tile.timing->Record(tile.trace_call, qmoe::CallbackEvent::ColdExpertsEnd);
  if (timed) {
    const auto end = std::chrono::steady_clock::now();
    timing_classify_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(classified - start).count());
    timing_cpu_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - classified).count());
    g_last_end_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count());
  }
  if (track_resident_scores && !async_failed_.load(std::memory_order_acquire)) {
    if (score_owner != this) {
      std::lock_guard<std::mutex> score_lk(score_owner->score_mutex_);
      if (score_owner->async_work_ &&
          score_owner->async_work_->expert_routes.size() == work.expert_routes.size()) {
        for (int e = 0; e < num_experts_; ++e) {
          const auto& follower_cold = work.expert_routes[e];
          if (!follower_cold.empty()) {
            auto& primary_cold = score_owner->async_work_->expert_routes[e];
            primary_cold.insert(primary_cold.end(), follower_cold.begin(), follower_cold.end());
          }
        }
      }
    }
    if (stage_obs) {
      std::vector<uint8_t> committed_inv_rows(
          work.expert_invocation_rows.begin(), work.expert_invocation_rows.end());
      const int committed_tile_routes = tile.tile_rows * static_cast<int>(k_);
      std::lock_guard<std::mutex> lk(tile.invocation->mutex);
      tile.invocation->commit_observation =
          [this, staged_routes = std::move(staged_routes), obs_phase_rows,
           obs_phase_expert_rows = std::move(obs_phase_expert_rows),
           committed_inv_rows = std::move(committed_inv_rows),
           committed_tile_routes]() {
            if (async_failed_.load(std::memory_order_acquire)) return;
            const QMoEOffload* owner = EffectiveScoreOwner();
            std::lock_guard<std::mutex> score_lk(owner->score_mutex_);
            for (const auto& r : staged_routes) {
              owner->RecordResidentRoute(r.phase, r.expert, r.hit, r.weight);
            }
            if (owner->continuous_decay_) {
              owner->CommitInvocationObservation(obs_phase_rows, obs_phase_expert_rows, committed_inv_rows.data());
            } else if (!owner->resident_phase_scores_) {
              owner->routes_since_decay_ += committed_tile_routes;
              if (owner->routes_since_decay_ >= owner->resident_decay_routes_) {
                for (auto& score : owner->expert_score_) score *= 0.5f;
                owner->routes_since_decay_ = 0;
              }
            }
          };
    } else {
      std::lock_guard<std::mutex> score_lk(score_owner->score_mutex_);
      if (score_owner->continuous_decay_) {
        score_owner->CommitInvocationObservation(obs_phase_rows, obs_phase_expert_rows, work.expert_invocation_rows.data());
      } else if (!score_owner->resident_phase_scores_) {
        score_owner->routes_since_decay_ += tile.tile_rows * static_cast<int>(k_);
        if (score_owner->routes_since_decay_ >= score_owner->resident_decay_routes_) {
          for (auto& score : score_owner->expert_score_) score *= 0.5f;
          score_owner->routes_since_decay_ = 0;
        }
      }
    }
  }
  if (tile.invocation) tile.invocation->MarkCpuDone();
}

namespace {
struct PendingAsyncTileReleaseEntry {
  const void* owner_scope = nullptr;
  cudaStream_t aux_stream = nullptr;
  cudaStream_t main_stream = nullptr;
  std::function<void()> release_fn;
};

std::mutex g_pending_async_tile_releases_mutex;
std::vector<PendingAsyncTileReleaseEntry> g_pending_async_tile_releases;

void RegisterPendingAsyncTileRelease(const void* owner_scope, cudaStream_t aux_stream,
                                     cudaStream_t main_stream, std::function<void()> fn) {
  std::lock_guard<std::mutex> lock(g_pending_async_tile_releases_mutex);
  g_pending_async_tile_releases.push_back({owner_scope, aux_stream, main_stream, std::move(fn)});
}

void DrainPendingAsyncTileReleases(const void* owner_scope, bool wait_streams = true) {
  std::vector<PendingAsyncTileReleaseEntry> matched;
  {
    std::lock_guard<std::mutex> lock(g_pending_async_tile_releases_mutex);
    for (auto it = g_pending_async_tile_releases.begin(); it != g_pending_async_tile_releases.end();) {
      if (owner_scope != nullptr && it->owner_scope == owner_scope) {
        matched.push_back(std::move(*it));
        it = g_pending_async_tile_releases.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (auto& entry : matched) {
    if (wait_streams) {
      if (entry.aux_stream) {
        static_cast<void>(cudaStreamSynchronize(entry.aux_stream));
      }
      if (entry.main_stream) {
        static_cast<void>(cudaStreamSynchronize(entry.main_stream));
      }
    }
    if (entry.release_fn) {
      entry.release_fn();
    }
  }
}
}  // namespace

Status QMoEOffload::ComputeSharedAsync(OpKernelContext* context, const Tensor* input, const Tensor* router,
                                       const Tensor* bias, const Tensor* phase, Tensor* output,
                                       int32_t* route_rows, int32_t* route_calls, int32_t* counts,
                                       int tile_rows) const {
  ORT_RETURN_IF(async_failed_.load(std::memory_order_acquire),
                "QMoEOffload async CPU expert path failed earlier: ", async_error_message_);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (async_in_flight_.load(std::memory_order_acquire)) {
    ORT_RETURN_IF(std::chrono::steady_clock::now() > deadline, "QMoEOffload async CPU scratch was never released.");
    std::this_thread::yield();
  }
  if (callback_timing_) callback_timing_->HostCheckpoint();
  const auto trace_call = callback_timing_
                              ? callback_timing_->Begin(static_cast<uint32_t>(tile_rows), qmoe::CallbackTiming::CaptureArmed())
                              : qmoe::CallbackTiming::Call{};
  auto trace = [&](qmoe::CallbackEvent kind, uint64_t detail = 0) {
    return trace_call ? callback_timing_->Record(trace_call, kind, detail) : uint64_t{0};
  };
#if defined(__linux__)
  if (trace_call) {
    char message[128];
    std::snprintf(message, sizeof(message), "qmoe_callback_anchor:%llu:%llu:%llu",
                  static_cast<unsigned long long>(callback_timing_->Pid()),
                  static_cast<unsigned long long>(callback_timing_->Instance()),
                  static_cast<unsigned long long>(trace_call.id));
    nvtxEventAttributes_t attributes{};
    attributes.version = NVTX_VERSION;
    attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attributes.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attributes.message.ascii = message;
    attributes.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    attributes.payload.ullValue = trace(qmoe::CallbackEvent::AnchorBefore);
    nvtxMarkEx(&attributes);
    trace(qmoe::CallbackEvent::AnchorAfter);
  }
#endif
  const auto stream = Stream(context);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture));
  const bool is_capturing = (capture != cudaStreamCaptureStatusNone);

  // Decode-sized warm-ups reach this path instead of ComputeShared, so they must also arm the post-warm-up trim.
  if (num_experts_ >= 64 && IsInQMoEWarmup(session_controller_.get())) {
    MarkQMoEWarmupTouchedHostPages(session_controller_.get());
  }

  if (!is_capturing) {
    if (layer_index_ == 0 && !IsInQMoEWarmup(session_controller_.get())) {
      MaybeTrimPostWarmupWorkingSet(session_controller_.get());
    }
    if (g_prefill_dma_active.load(std::memory_order_acquire)) {
      FinalizeQMoEPrefillAndSeedDecode(device_id_, stream, session_controller_.get());
    } else if (!IsInQMoEWarmup(session_controller_.get()) &&
               ConsumeQMoEPrefillNewTurn(session_controller_.get())) {
      FinalizeQMoEPrefillAndSeedDecode(device_id_, stream, session_controller_.get());
    }
    if (!shared_primary_cache_ && resident_slots_ > 0 && !IsInQMoEWarmup(session_controller_.get())) {
      const bool cross_layer_promo =
          doorbell_enabled_ && spare_slots_ > 0 && bg_promo_stream_ &&
          ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_CROSS_LAYER_PROMO", 0) == 1;
      const bool prev_doorbell_in_flight =
          doorbell_enabled_ && decode_state_ && decode_state_->doorbell_done_host &&
          (*decode_state_->doorbell_done_host < decode_state_->launched_seq);
      const bool should_promote_step =
          !prev_doorbell_in_flight &&
          (!doorbell_enabled_ || !decode_state_ || last_promoted_async_seq_ < async_launched_seq_);
      const bool allow_new_promo = !cross_layer_promo && should_promote_step;
      if (allow_new_promo) {
        last_promoted_async_seq_ = async_launched_seq_;
        if (decode_state_) {
          decode_state_->last_promoted_seq = decode_state_->launched_seq;
        }
      }
      if (!pending_promotions_.empty() || (allow_new_promo && (sync_routes_pending_ || async_work_ != nullptr))) {
        if (sync_routes_pending_) {
          ORT_RETURN_IF_ERROR(PromoteResident(stream, last_cold_routes_, allow_new_promo ? 0 : -1));
        } else if (async_work_ != nullptr) {
          InlinedVector<InlinedVector<int>> snap_routes;
          {
            std::lock_guard<std::mutex> score_lk(score_mutex_);
            snap_routes = async_work_->expert_routes;
          }
          ORT_RETURN_IF_ERROR(PromoteResident(stream, snap_routes, allow_new_promo ? 0 : -1));
        } else {
          InlinedVector<InlinedVector<int>> empty_routes;
          ORT_RETURN_IF_ERROR(PromoteResident(stream, empty_routes, -1));
        }
      }
      sync_routes_pending_ = false;
      if (slot_table_dirty_) {
        int* dst_table = CurrentSlotTableDev();
        if (owned_layer_cache_) {
          std::lock_guard<std::mutex> lock(SharedLayerCache::Mutex());
          owned_layer_cache_->slot_table_dev_ptr = dst_table;
        }
        const int* src_table = expert_slot_.data();
        if (decode_state_ && decode_state_->pinned_slot_table) {
          std::memcpy(decode_state_->pinned_slot_table, expert_slot_.data(),
                      SafeInt<size_t>(num_experts_) * sizeof(int));
          src_table = decode_state_->pinned_slot_table;
        }
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(dst_table, src_table,
                                             SafeInt<size_t>(num_experts_) * sizeof(int),
                                             cudaMemcpyHostToDevice, stream));
        slot_table_dirty_ = false;
      }
    }
  }

  // O(1) check on common partial-resident decode path; full scan only when resident_slots_ == num_experts_ or slot 0 is empty.
  bool has_any_resident = false;
  bool all_experts_resident = false;
  uint8_t* eff_slab_ptr = EffectiveResidentSlabPtr();
  const auto& eff_slot_expert = EffectiveSlotExpert();
  const int eff_phys_slots = EffectivePhysicalSlots();
  const int eff_res_slots = EffectiveResidentSlots();
  if (eff_res_slots > 0 && eff_slab_ptr != nullptr) {
    if (eff_res_slots < num_experts_ && !eff_slot_expert.empty() && eff_slot_expert[0] >= 0) {
      has_any_resident = true;
    } else {
      int active_residents = 0;
      const int scan_cap = std::min(static_cast<int>(eff_slot_expert.size()), eff_phys_slots);
      for (int idx = 0; idx < scan_cap; ++idx) {
        if (eff_slot_expert[idx] >= 0) ++active_residents;
      }
      has_any_resident = (active_residents > 0);
      all_experts_resident = (active_residents == num_experts_);
    }
  }
  const bool has_diag_outputs = (route_rows != nullptr || route_calls != nullptr || counts != nullptr);
  const bool resident = has_any_resident;
  const bool static_full_resident = all_experts_resident &&
                                    EffectiveScoreOwner()->pending_promotions_.empty() &&
                                    (!slot_table_dirty_ || shared_primary_cache_ != nullptr) &&
                                    !has_diag_outputs && !trace_call && (phase == nullptr);
  const bool use_persistent_decode =
      !static_full_resident &&
      ((tile_rows <= std::max(4, async_max_tokens_) && !has_diag_outputs && !trace_call && (phase == nullptr) &&
        (!bias || fc2_bias_gpu_ != nullptr || bias->Location().device.Type() == OrtDevice::GPU)) ||
       is_capturing);

  const size_t elem_size = sizeof(uint16_t);
  const int routes = SafeInt<int>(tile_rows) * k_;
  // The persistent decode state is shared by every captured graph, so its layout must not depend on the shape being
  // captured; size it for the largest row count that can use it.
  const int persistent_cap_rows = std::max(8, async_max_tokens_);
  const int cap_rows = use_persistent_decode ? std::max(tile_rows, persistent_cap_rows) : tile_rows;
  const int cap_routes = SafeInt<int>(cap_rows) * k_;
  const int route_slots = nvfp4_mode_ ? cap_routes : std::max(max_routes_, kGroupedMoeMinRows);
  const int compute_rows = nvfp4_mode_ ? routes : std::max(routes, kGroupedMoeMinRows);
  const size_t route_bytes = SafeInt<size_t>(route_slots) * sizeof(int);
  const size_t contribution_bytes = SafeInt<size_t>(nvfp4_mode_ ? cap_routes : max_routes_) * hidden_size_ * elem_size;
  const size_t resident_row_bytes = SafeInt<size_t>(route_slots) * hidden_size_ * elem_size;
  const size_t nvfp4_inter_bytes = nvfp4_mode_ ? static_cast<size_t>(SafeInt<size_t>(route_slots) * inter_size_ * elem_size) : size_t{0};
  const bool has_bias = (bias != nullptr) || (fc2_bias_gpu_ != nullptr);
  const bool fused_static_full_resident =
      static_full_resident && nvfp4_mode_ && is_bf16_ && !has_bias && fuse_merge_finalize_ &&
      (hidden_size_ & 7) == 0 && k_ <= 16;
  const bool use_doorbell =
      doorbell_enabled_ && use_persistent_decode && resident && !static_full_resident && compute_rows <= 256;
  const bool aux = async_aux_ && resident && !static_full_resident && !use_doorbell;

  size_t gpu_bytes = 0;
  const size_t scale_offset = AddSlab(route_bytes, gpu_bytes);
  const size_t index_offset = AddSlab(route_bytes, gpu_bytes);
  const size_t unit_offset = fused_static_full_resident ? 0 : AddSlab(route_bytes, gpu_bytes);
  const size_t identity_offset = fused_static_full_resident ? 0 : AddSlab(route_bytes, gpu_bytes);
  const size_t contribution_offset = fused_static_full_resident ? 0 : AddSlab(contribution_bytes, gpu_bytes);
  const size_t bias_offset = has_bias ? AddSlab(contribution_bytes, gpu_bytes) : 0;
  const size_t hit_ids_offset = resident ? AddSlab(route_bytes, gpu_bytes) : 0;
  const size_t hit_compact_offset = resident ? AddSlab(route_bytes, gpu_bytes) : 0;
  const size_t hit_flag_offset = resident ? AddSlab(route_bytes, gpu_bytes) : 0;
  const size_t permutation_offset = (resident && !fused_static_full_resident) ? AddSlab(route_bytes, gpu_bytes) : 0;
  const size_t gathered_offset = (!nvfp4_mode_ && resident) ? AddSlab(resident_row_bytes, gpu_bytes) : 0;
  const size_t wave_output_offset = resident ? AddSlab(resident_row_bytes, gpu_bytes) : 0;
  const size_t nvfp4_inter_offset = (nvfp4_mode_ && resident) ? AddSlab(nvfp4_inter_bytes, gpu_bytes) : 0;
  const size_t cpu_rows_offset = (resident && !fused_static_full_resident) ? AddSlab(contribution_bytes, gpu_bytes) : 0;
  const size_t workspace_offset = (!nvfp4_mode_ && resident) ? AddSlab(resident_workspace_bytes_, gpu_bytes) : 0;

  size_t host_bytes = 0;
  const size_t host_index_offset = AddSlab(SafeInt<size_t>(cap_routes) * sizeof(int), host_bytes);
  const size_t host_phase_offset = AddSlab(cap_rows, host_bytes);
  const size_t host_input_offset = AddSlab(SafeInt<size_t>(cap_rows) * hidden_size_ * elem_size, host_bytes);
  const size_t host_result_offset = AddSlab(SafeInt<size_t>(cap_routes) * hidden_size_ * elem_size, host_bytes);
  ORT_RETURN_IF(gpu_bytes > shared_gpu_limit_ || (!static_full_resident && host_bytes > shared_pinned_limit_),
                "QMoEOffload shared scratch exceeds configured GPU or pinned limits.");

  IAllocatorUniquePtr<uint8_t> scratch;
  std::shared_ptr<bool> completed;
  IAllocatorUniquePtr<uint8_t> pinned;
  uint8_t* base = nullptr;
  uint8_t* pinned_base = nullptr;
  if (use_persistent_decode) {
    ORT_RETURN_IF_ERROR(EnsurePersistentDecodeState(context, gpu_bytes, host_bytes, stream));
    decode_state_->last_host_index_offset = host_index_offset;
    decode_state_->last_host_input_offset = host_input_offset;
    decode_state_->last_host_result_offset = host_result_offset;
    base = decode_state_->scratch.get();
    pinned_base = decode_state_->pinned.get();
    completed = decode_state_->completed;
  } else {
    scratch = GetScratchBuffer<uint8_t>(gpu_bytes, GetComputeStream(context));
    completed = std::make_shared<bool>(false);
    if (!static_full_resident) {
      const void* owner_scope = session_controller_ ? static_cast<const void*>(session_controller_.get())
                                                    : static_cast<const void*>(this);
      try {
        pinned = AllocateReusableQMoEPinnedBuffer(host_bytes, shared_pinned_limit_, completed);
      } catch (const std::runtime_error&) {
        if (aux_stream_) CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(aux_stream_));
        CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
        DrainPendingAsyncTileReleases(owner_scope, /*wait_streams=*/true);
        pinned = AllocateReusableQMoEPinnedBuffer(host_bytes, shared_pinned_limit_, completed);
      }
    }
    ORT_RETURN_IF_NOT(scratch && (static_full_resident || pinned), "QMoEOffload cannot allocate bounded shared scratch.");
    base = scratch.get();
    pinned_base = pinned ? pinned.get() : nullptr;
  }

  auto* scales = reinterpret_cast<float*>(base + scale_offset);
  auto* indices = reinterpret_cast<int*>(base + index_offset);
  auto* unit_scales = fused_static_full_resident ? nullptr : reinterpret_cast<float*>(base + unit_offset);
  auto* identity = fused_static_full_resident ? nullptr : reinterpret_cast<int*>(base + identity_offset);
  auto* contributions = fused_static_full_resident ? nullptr : (base + contribution_offset);
  auto* route_bias = has_bias ? (base + bias_offset) : nullptr;
  auto* host_indices = pinned_base ? reinterpret_cast<int*>(pinned_base + host_index_offset) : nullptr;
  auto* host_phases = pinned_base ? reinterpret_cast<int8_t*>(pinned_base + host_phase_offset) : nullptr;
  auto* host_input = pinned_base ? (pinned_base + host_input_offset) : nullptr;
  auto* host_result = pinned_base ? (pinned_base + host_result_offset) : nullptr;
  auto* hit_ids = reinterpret_cast<int*>(base + hit_ids_offset);
  auto* hit_compact = reinterpret_cast<int*>(base + hit_compact_offset);
  auto* hit_flag = reinterpret_cast<int*>(base + hit_flag_offset);
  auto* permutation = fused_static_full_resident ? nullptr : reinterpret_cast<int*>(base + permutation_offset);
  auto* gathered = base + gathered_offset;
  auto* wave_output = base + wave_output_offset;
  auto* nvfp4_inter_buf = base + nvfp4_inter_offset;
  auto* cpu_rows = fused_static_full_resident ? nullptr : (base + cpu_rows_offset);
  auto* workspace = reinterpret_cast<char*>(base + workspace_offset);

  const void* bias_gpu_ptr = fc2_bias_gpu_ ? fc2_bias_gpu_.get()
                                           : (bias && bias->Location().device.Type() == OrtDevice::GPU ? bias->DataRaw() : nullptr);
  IAllocatorUniquePtr<uint8_t> transient_bias_gpu;
  if (!bias_gpu_ptr && bias && bias->Location().device.Type() == OrtDevice::CPU) {
    transient_bias_gpu = GetScratchBuffer<uint8_t>(bias->SizeInBytes(), GetComputeStream(context));
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(transient_bias_gpu.get(), bias->DataRaw(), bias->SizeInBytes(),
                                         cudaMemcpyHostToDevice, stream));
    bias_gpu_ptr = transient_bias_gpu.get();
  }

  const void* finalize_bias_gpu_ptr = int3_bank_mode_ ? nullptr : bias_gpu_ptr;

  std::unique_ptr<AsyncTile> owned;
  bool failed = false;
  bool aux_used = false;
  StreamDrain drain(stream, failed, completed);
  const ck::MOEParallelismConfig parallelism;

  std::shared_ptr<onnxruntime::cuda::QMoEInvocationRecord> invocation_rec;
  if (use_persistent_decode) {
    invocation_rec = decode_state_->invocation_rec;
    invocation_rec->cpu_done = false;
    invocation_rec->completed = false;
    invocation_rec->failed = false;
    invocation_rec->error_message.clear();
    invocation_rec->commit_observation = nullptr;
    invocation_rec->drain_device = nullptr;
    invocation_rec->main_stream = nullptr;
    invocation_rec->has_main_stream = false;
  } else {
    invocation_rec = std::make_shared<onnxruntime::cuda::QMoEInvocationRecord>();
    invocation_rec->layer_index = layer_index_;
    invocation_rec->node_name = Info().node().Name();
  }

  auto enqueue_hits = [&]() -> Status {
    const ck::ActivationParams runner_activation = BuildRunnerActivationParams(
        activation_type_, activation_alpha_, activation_beta_, swiglu_limit_, swiglu_fusion_, is_situ_);
    uint8_t* slab = EffectiveResidentSlabPtr();
    const auto& eff_bank_offs = EffectiveResidentBankOffsets();
    const int eff_phys = EffectiveMaxPhysicalSlots();
    if (nvfp4_mode_) {
      const uint8_t* fc1_w = slab + eff_bank_offs[0];
      const uint8_t* fc2_w = slab + eff_bank_offs[1];
      const uint8_t* fc1_s = slab + eff_bank_offs[2];
      const uint8_t* fc2_s = slab + eff_bank_offs[3];
      const void* fc1_bias_dev = EffectiveResidentFc1BiasPtr();
      if (int3_bank_mode_) {
        Int3MoeParams p{};
        p.tensor_core_min_routes = int3_tc_min_routes_;
        p.input = input->DataRaw();
        p.output = nullptr;
        p.activation = nvfp4_inter_buf;
        p.fc2_partial = wave_output;
        p.experts = hit_compact;
        p.num_experts = eff_phys;
        p.fc1 = {fc1_w, fc1_s, nullptr, fc1_bias_dev, 3};
        p.fc2 = {fc2_w, fc2_s, nullptr, bias_gpu_ptr, 3};
        p.rows = tile_rows;
        p.hidden = hidden_size_;
        p.intermediate = inter_size_;
        p.top_k = static_cast<int>(k_);
        p.block_size = int3_block_size_;
        p.alpha = activation_alpha_;
        p.beta = activation_beta_;
        p.limit = swiglu_limit_;
        p.is_bfloat16 = is_bf16_;
        p.source_route_ids = hit_ids;
        // hit_ids holds input token indices here (route / k), not original route indices. Rows are already indexed by
        // original route, so a null map lets the kernels look up the FC2 bias with indices[route].
        p.fc2_bias_route_ids = nullptr;
        p.fc2_bias_expert_indices = indices;
        p.input_is_gathered = false;
        p.total_routes_override = routes;
        bool used_tc = false;
        CUDA_RETURN_IF_ERROR(LaunchInt3Moe(p, stream, nullptr, &used_tc));
        if (resident_log_) {
          std::fprintf(stderr, "QMoEOffload INT3 decode layer=%lld routes=%d tc=%d\n",
                       static_cast<long long>(layer_index_), routes, used_tc ? 1 : 0);
        }
        return Status::OK();
      }
      if (int2_bank_mode_) {
        if (is_bf16_) {
          gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint2b_t>(
              reinterpret_cast<const __nv_bfloat16*>(input->DataRaw()),
              reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
              reinterpret_cast<const __nv_bfloat16*>(fc1_s),
              static_cast<const __nv_bfloat16*>(fc1_bias_dev),
              reinterpret_cast<__nv_bfloat16*>(nvfp4_inter_buf),
              nullptr, hit_compact, eff_phys, routes, inter_size_, hidden_size_, int2_block_size_, sm_,
              runner_activation, hit_ids, tile_rows, nullptr, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
              ,
              moe_tc_min_rows_
#endif
          );
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
          gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint2b_t>(
              reinterpret_cast<const __nv_bfloat16*>(nvfp4_inter_buf),
              reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
              reinterpret_cast<const __nv_bfloat16*>(fc2_s),
              nullptr,
              reinterpret_cast<__nv_bfloat16*>(wave_output),
              nullptr, hit_compact, eff_phys, routes, hidden_size_, inter_size_, int2_block_size_, sm_, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
              ,
              moe_tc_min_rows_
#endif
          );
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
        } else {
          gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint2b_t>(
              reinterpret_cast<const half*>(input->DataRaw()),
              reinterpret_cast<const cutlass::uint2b_t*>(fc1_w),
              reinterpret_cast<const half*>(fc1_s),
              static_cast<const half*>(fc1_bias_dev),
              reinterpret_cast<half*>(nvfp4_inter_buf),
              nullptr, hit_compact, eff_phys, routes, inter_size_, hidden_size_, int2_block_size_, sm_,
              runner_activation, hit_ids, tile_rows, nullptr, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
              ,
              moe_tc_min_rows_
#endif
          );
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
          gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint2b_t>(
              reinterpret_cast<const half*>(nvfp4_inter_buf),
              reinterpret_cast<const cutlass::uint2b_t*>(fc2_w),
              reinterpret_cast<const half*>(fc2_s),
              nullptr,
              reinterpret_cast<half*>(wave_output),
              nullptr, hit_compact, eff_phys, routes, hidden_size_, inter_size_, int2_block_size_, sm_, stream
#if __has_include("contrib_ops/cuda/cuda_session_options.h")
              ,
              moe_tc_min_rows_
#endif
          );
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        return Status::OK();
      }
      if (int4_bank_mode_) {
        if (is_bf16_) {
          const bool fc1_tc = gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<__nv_bfloat16, cutlass::uint4b_t>(
              reinterpret_cast<const __nv_bfloat16*>(input->DataRaw()),
              reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
              reinterpret_cast<const __nv_bfloat16*>(fc1_s),
              static_cast<const __nv_bfloat16*>(fc1_bias_dev),
              reinterpret_cast<__nv_bfloat16*>(nvfp4_inter_buf),
              nullptr, hit_compact, eff_phys, routes, inter_size_, hidden_size_, 32, sm_,
              runner_activation, hit_ids, tile_rows, nullptr, stream,
              moe_tc_min_rows_);
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
          const bool fc2_tc = gemv::launch_moe_gemv_int_symmetric<__nv_bfloat16, cutlass::uint4b_t>(
              reinterpret_cast<const __nv_bfloat16*>(nvfp4_inter_buf),
              reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
              reinterpret_cast<const __nv_bfloat16*>(fc2_s),
              nullptr,
              reinterpret_cast<__nv_bfloat16*>(wave_output),
              nullptr, hit_compact, eff_phys, routes, hidden_size_, inter_size_, 32, sm_, stream,
              moe_tc_min_rows_);
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
          if (resident_log_ && fc1_tc && fc2_tc) {
            std::fprintf(stderr, "QMoEOffload INT4 TC decode layer=%lld routes=%d\n",
                         static_cast<long long>(layer_index_), routes);
          }
        } else {
          gemv::launch_moe_gemv_int_symmetric_interleaved_swiglu<half, cutlass::uint4b_t>(
              reinterpret_cast<const half*>(input->DataRaw()),
              reinterpret_cast<const cutlass::uint4b_t*>(fc1_w),
              reinterpret_cast<const half*>(fc1_s),
              static_cast<const half*>(fc1_bias_dev),
              reinterpret_cast<half*>(nvfp4_inter_buf),
              nullptr, hit_compact, eff_phys, routes, inter_size_, hidden_size_, 32, sm_,
              runner_activation, hit_ids, tile_rows, nullptr, stream,
              moe_tc_min_rows_);
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
          gemv::launch_moe_gemv_int_symmetric<half, cutlass::uint4b_t>(
              reinterpret_cast<const half*>(nvfp4_inter_buf),
              reinterpret_cast<const cutlass::uint4b_t*>(fc2_w),
              reinterpret_cast<const half*>(fc2_s),
              nullptr,
              reinterpret_cast<half*>(wave_output),
              nullptr, hit_compact, eff_phys, routes, hidden_size_, inter_size_, 32, sm_, stream,
              moe_tc_min_rows_);
          CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        return Status::OK();
      }
      const float* fc1_g = reinterpret_cast<const float*>(slab + eff_bank_offs[4]);
      const float* fc2_g = reinterpret_cast<const float*>(slab + eff_bank_offs[5]);
      if (relu2_mode_) {
        const float clamp = std::isfinite(swiglu_limit_) && swiglu_limit_ > 0.0f ? swiglu_limit_ : 0.0f;
        return is_bf16_ ? LaunchMxfp4Relu2HitRoutes<__nv_bfloat16>(
                              input->DataRaw(), hit_ids, tile_rows, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g,
                              nvfp4_inter_buf, wave_output, hit_compact, eff_phys, routes, inter_size_, hidden_size_,
                              sm_, clamp, stream)
                        : LaunchMxfp4Relu2HitRoutes<half>(
                              input->DataRaw(), hit_ids, tile_rows, fc1_w, fc1_s, fc1_g, fc2_w, fc2_s, fc2_g,
                              nvfp4_inter_buf, wave_output, hit_compact, eff_phys, routes, inter_size_, hidden_size_,
                              sm_, clamp, stream);
      }
      const int fp4_group = mxfp4_mode_ ? 32 : 16;
      if (is_bf16_) {
        gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(input->DataRaw()), fc1_w,
            nullptr, fc1_s, fc1_g, static_cast<const __nv_bfloat16*>(fc1_bias_dev),
            reinterpret_cast<__nv_bfloat16*>(nvfp4_inter_buf), nullptr, hit_compact, eff_phys,
            routes, inter_size_, hidden_size_, fp4_group, sm_, runner_activation, gemv::MoeGemvConfig::kDefault,
            false, true, hit_ids, tile_rows, stream, true, nvfp4_fc1_decode_scale_eligible_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        gemv::launch_moe_gemv_fp4_symmetric<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(nvfp4_inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
            reinterpret_cast<__nv_bfloat16*>(wave_output), nullptr, hit_compact, eff_phys,
            routes, hidden_size_, inter_size_, fp4_group, sm_, gemv::MoeGemvConfig::kDefault,
            false, true, stream, true, nvfp4_fc2_decode_scale_eligible_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
      } else {
        gemv::launch_moe_gemv_fp4_symmetric_interleaved_swiglu<half>(
            reinterpret_cast<const half*>(input->DataRaw()), fc1_w,
            nullptr, fc1_s, fc1_g, static_cast<const half*>(fc1_bias_dev),
            reinterpret_cast<half*>(nvfp4_inter_buf), nullptr, hit_compact, eff_phys,
            routes, inter_size_, hidden_size_, fp4_group, sm_, runner_activation, gemv::MoeGemvConfig::kDefault,
            false, true, hit_ids, tile_rows, stream, true, nvfp4_fc1_decode_scale_eligible_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        gemv::launch_moe_gemv_fp4_symmetric<half>(
            reinterpret_cast<const half*>(nvfp4_inter_buf), fc2_w, nullptr, fc2_s, fc2_g, nullptr,
            reinterpret_cast<half*>(wave_output), nullptr, hit_compact, eff_phys,
            routes, hidden_size_, inter_size_, fp4_group, sm_, gemv::MoeGemvConfig::kDefault,
            false, true, stream, true, nvfp4_fc2_decode_scale_eligible_);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
      }
      return Status::OK();
    }
    const auto quantization = ck::QuantParams::GroupWise(32, slab + eff_bank_offs[2], slab + eff_bank_offs[3]);
    CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadGather(reinterpret_cast<const half*>(input->DataRaw()), hit_ids,
                                                 reinterpret_cast<half*>(gathered), compute_rows, hidden_size_,
                                                 static_cast<int>(k_), stream));
    runner_->runMoe(reinterpret_cast<half*>(gathered), nullptr, hit_compact, unit_scales,
                    slab + eff_bank_offs[0], reinterpret_cast<const void*>(slab + eff_bank_offs[4]), activation_type_,
                    slab + eff_bank_offs[1], nullptr, quantization, compute_rows, hidden_size_, inter_size_,
                    eff_phys, 1, workspace, reinterpret_cast<half*>(wave_output), permutation, parallelism, runner_activation, {}, stream);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::OK();
  };

  auto record_slot_and_final_events = [&]() -> Status {
    if (!session_controller_ && !is_capturing) {
      if (resident && resident_promotions_ > 0 && spare_slots_ > 0) {
        if (!slot_reader_done_) {
          CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&slot_reader_done_, cudaEventDisableTiming));
        }
        CUDA_RETURN_IF_ERROR(cudaEventRecord(slot_reader_done_, stream));
        slot_reader_done_recorded_ = true;
      }
      if (!final_device_done_) {
        CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&final_device_done_, cudaEventDisableTiming));
      }
      CUDA_RETURN_IF_ERROR(cudaEventRecord(final_device_done_, stream));
      final_device_done_recorded_.store(true, std::memory_order_release);
    }
    return Status::OK();
  };

  auto enqueue = [&]() -> Status {
    const Tensor* router_bias_opt = (routing_type_ == 1) ? context->Input<Tensor>(14) : nullptr;
    const int* eff_slot_table_dev = EffectiveSlotTableDev();
    const int64_t* d_active_rows = onnxruntime::cuda::CapturedDecodeActiveRows(stream);
    const float softmax_min_w = (!resident || !skip_tail_cold_only_) ? min_expert_weight_ : 0.0f;
    LaunchOffloadRouterTopK(router, router_bias_opt, 0, tile_rows, scales, indices, softmax_min_w, stream);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    if (v4_planned_mode_ && v4_policy_.tail_substitution_threshold > 0.0f &&
        tile_rows <= kQMoETailSubstitutionMaxRows && k_ > 0 && k_ <= 32 &&
        v4_policy_.tail_substitution_min_rank < static_cast<int>(k_) &&
        resident && !all_experts_resident && eff_slot_table_dev != nullptr) {
      auto* telemetry = use_persistent_decode ? decode_state_->telemetry : nullptr;
      if (routing_type_ == 1) {
        auto dtype_code = [](const Tensor* t) -> int {
          if (!t || t->IsDataType<float>()) return 0;
          if (t->IsDataType<MLFloat16>()) return 1;
          return 2;
        };
        CUDA_RETURN_IF_ERROR(LaunchQMoESigmoidTailSubstitution(
            router->DataRaw(), dtype_code(router),
            router_bias_opt ? router_bias_opt->DataRaw() : nullptr, dtype_code(router_bias_opt),
            scales, indices, eff_slot_table_dev, tile_rows, num_experts_, static_cast<int>(k_),
            v4_policy_.tail_substitution_min_rank, v4_policy_.tail_substitution_threshold,
            normalize_routing_weights_, routed_scaling_factor_, stream, telemetry, 0.0f, d_active_rows));
      } else if (router->IsDataType<float>()) {
        CUDA_RETURN_IF_ERROR(LaunchQMoETailSubstitution(
            reinterpret_cast<const float*>(router->DataRaw()), scales, indices, eff_slot_table_dev,
            tile_rows, num_experts_, static_cast<int>(k_), v4_policy_.tail_substitution_min_rank,
            v4_policy_.tail_substitution_threshold, normalize_routing_weights_, stream, telemetry, d_active_rows));
      } else if (router->IsDataType<BFloat16>()) {
        CUDA_RETURN_IF_ERROR(LaunchQMoETailSubstitution(
            reinterpret_cast<const __nv_bfloat16*>(router->DataRaw()), scales, indices, eff_slot_table_dev,
            tile_rows, num_experts_, static_cast<int>(k_), v4_policy_.tail_substitution_min_rank,
            v4_policy_.tail_substitution_threshold, normalize_routing_weights_, stream, telemetry, d_active_rows));
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoETailSubstitution(
            reinterpret_cast<const half*>(router->DataRaw()), scales, indices, eff_slot_table_dev,
            tile_rows, num_experts_, static_cast<int>(k_), v4_policy_.tail_substitution_min_rank,
            v4_policy_.tail_substitution_threshold, normalize_routing_weights_, stream, telemetry, d_active_rows));
      }
    }

    // Statically full, populated, published placement fast path (v3 Section 7.3 / F6):
    // Skip CPU D2H, host callback, and H2D result upload when all E experts are resident on GPU.
    if (static_full_resident) {
      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadClassify(
          indices, eff_slot_table_dev, num_experts_, routes,
          compute_rows, hit_ids, hit_compact, hit_flag, stream, dummy_slot_index_,
          fused_static_full_resident ? nullptr : unit_scales,
          fused_static_full_resident ? nullptr : identity,
          nvfp4_mode_ ? static_cast<int>(k_) : 0,
          nullptr, nullptr, nullptr, 0,
          nullptr, nullptr, nullptr, tile_rows,
          false, nullptr, nullptr,
          (d_active_rows != nullptr) ? scales : nullptr, 0.0f,
          static_cast<int>(k_), nullptr,
          nullptr, nullptr, 0, d_active_rows));
      ORT_RETURN_IF_ERROR(enqueue_hits());
      if (fused_static_full_resident && !finalize_bias_gpu_ptr) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMergeFinalizeCombine(
            reinterpret_cast<const __nv_bfloat16*>(wave_output),
            nullptr, hit_flag, scales,
            reinterpret_cast<__nv_bfloat16*>(output->MutableDataRaw()),
            nullptr, hidden_size_, tile_rows, static_cast<int>(k_),
            stream, nullptr, nullptr, 0));
      } else {
        if (is_bf16_) {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMerge(
              reinterpret_cast<const __nv_bfloat16*>(wave_output),
              reinterpret_cast<const __nv_bfloat16*>(cpu_rows), hit_flag,
              reinterpret_cast<__nv_bfloat16*>(contributions), routes, hidden_size_,
              tile_rows, static_cast<int>(k_), stream));
        } else {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMerge(
              reinterpret_cast<const half*>(wave_output),
              reinterpret_cast<const half*>(cpu_rows), hit_flag,
              reinterpret_cast<half*>(contributions), routes, hidden_size_,
              tile_rows, static_cast<int>(k_), stream));
        }
        if (finalize_bias_gpu_ptr) {
          if (is_bf16_) {
            CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
                reinterpret_cast<const __nv_bfloat16*>(finalize_bias_gpu_ptr), indices, identity,
                reinterpret_cast<__nv_bfloat16*>(route_bias), routes, hidden_size_, num_experts_, stream));
          } else {
            CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
                reinterpret_cast<const half*>(finalize_bias_gpu_ptr), indices, identity,
                reinterpret_cast<half*>(route_bias), routes, hidden_size_, num_experts_, stream));
          }
        }
        if (is_bf16_) {
          ck::finalizeMoeRoutingKernelLauncher<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
              reinterpret_cast<const __nv_bfloat16*>(contributions),
              reinterpret_cast<__nv_bfloat16*>(output->MutableDataRaw()),
              finalize_bias_gpu_ptr ? reinterpret_cast<const __nv_bfloat16*>(route_bias) : nullptr,
              scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
              static_cast<int>(k_), routes, parallelism, false, stream);
        } else {
          ck::finalizeMoeRoutingKernelLauncher<half, half, half>(
              reinterpret_cast<const half*>(contributions),
              reinterpret_cast<half*>(output->MutableDataRaw()),
              finalize_bias_gpu_ptr ? reinterpret_cast<const half*>(route_bias) : nullptr,
              scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
              static_cast<int>(k_), routes, parallelism, false, stream);
        }
      }
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      ORT_RETURN_IF_ERROR(record_slot_and_final_events());
      if (session_controller_) {
        if (!is_capturing && !IsInQMoEWarmup(session_controller_.get())) {
          const uint64_t r_cnt = static_cast<uint64_t>(routes);
          invocation_rec->commit_observation = [this, r_cnt]() {
            resident_hit_routes_ += r_cnt;
            resident_total_routes_ += r_cnt;
            phase_hit_routes_[1] += r_cnt;
            phase_total_routes_[1] += r_cnt;
          };
        }
        invocation_rec->main_stream = stream;
        invocation_rec->has_main_stream = true;
        session_controller_->RegisterInvocation(invocation_rec);
      } else if (!is_capturing) {
        resident_hit_routes_ += static_cast<uint64_t>(routes);
        resident_total_routes_ += static_cast<uint64_t>(routes);
        phase_hit_routes_[1] += static_cast<uint64_t>(routes);
        phase_total_routes_[1] += static_cast<uint64_t>(routes);
      }
      return Status::OK();
    }

    if (use_doorbell) {
      AsyncTile& tile = *decode_state_->tile;
      tile.tile_rows = tile_rows;
      tile.host_indices = host_indices;
      tile.host_phases = host_phases;
      tile.has_phases = false;
      tile.host_input = host_input;
      tile.host_result = host_result;
      tile.route_rows = nullptr;
      tile.route_calls = nullptr;
      tile.counts = nullptr;
      tile.staged_for_run_end = (session_controller_ != nullptr && !is_capturing);
      if (!is_capturing) {
        ++decode_state_->launched_seq;
        ++async_launched_seq_;
        ++doorbell_runs_;
        DoorbellService::Instance().NotifyPending(1);
      }
      const int n_peers = static_cast<int>(peer_devices_.size());
      const bool use_peer_decode =
          HasPeerDecode() && n_peers > 0 && d_peer_slot_table_primary_ != nullptr &&
          decode_state_->d_pinned_on_peer[0] != nullptr && session_controller_ != nullptr && owner_node_ != nullptr;
      if (use_peer_decode) {
        if (is_capturing) {
          session_controller_->RecordCapturedPeerDecodeNode(owner_node_, tile_rows);
        } else {
          ORT_RETURN_IF_ERROR(session_controller_->LaunchEagerPeerDecodeNode(owner_node_, tile_rows));
        }
      }
      const volatile uint64_t* peer_done_host_ptr =
          use_peer_decode ? decode_state_->peer_doorbell_done_host : nullptr;
      const int input_vec4_count =
          static_cast<int>((SafeInt<size_t>(tile_rows) * hidden_size_ * elem_size) / sizeof(uint4));
      const bool allow_zero_cold_bypass =
          (v4_policy_.skip_zero_cold_doorbell || use_peer_decode) &&
          (use_peer_decode ||
           (EffectiveScoreOwner()->resident_promotions_ == 0 &&
            !DoorbellService::Instance().CrossLayerPromotionEnabled()));
      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadClassify(
          indices, eff_slot_table_dev, num_experts_, routes,
          compute_rows, hit_ids, hit_compact, hit_flag, stream, dummy_slot_index_,
          unit_scales, identity, nvfp4_mode_ ? static_cast<int>(k_) : 0,
          host_indices, input->DataRaw(), host_input, input_vec4_count,
          decode_state_->doorbell_seq_dev, decode_state_->doorbell_req_host,
          decode_state_->doorbell_tile_rows_host, tile_rows,
          allow_zero_cold_bypass,
          decode_state_->doorbell_done_host, decode_state_->telemetry,
          (skip_tail_cold_only_ || d_active_rows != nullptr) ? scales : nullptr,
          skip_tail_cold_only_ ? min_expert_weight_ : 0.0f,
          static_cast<int>(k_), scales,
          use_peer_decode ? d_peer_slot_table_primary_ : nullptr,
          use_peer_decode ? decode_state_->peer_doorbell_req_host : nullptr,
          use_peer_decode ? n_peers : 0, d_active_rows));
      ORT_RETURN_IF_ERROR(enqueue_hits());
      if (finalize_bias_gpu_ptr) {
        if (is_bf16_) {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
              reinterpret_cast<const __nv_bfloat16*>(finalize_bias_gpu_ptr), indices, identity,
              reinterpret_cast<__nv_bfloat16*>(route_bias), routes, hidden_size_, num_experts_, stream));
        } else {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
              reinterpret_cast<const half*>(finalize_bias_gpu_ptr), indices, identity,
              reinterpret_cast<half*>(route_bias), routes, hidden_size_, num_experts_, stream));
        }
      }
      if (is_bf16_) {
        decode_state_->deferred_wave_output = reinterpret_cast<const __nv_bfloat16*>(wave_output);
        decode_state_->deferred_host_result = reinterpret_cast<const __nv_bfloat16*>(host_result);
        decode_state_->deferred_hit_flag = hit_flag;
        decode_state_->deferred_contributions = reinterpret_cast<__nv_bfloat16*>(contributions);
        decode_state_->deferred_scales = scales;
        decode_state_->deferred_identity = identity;
        decode_state_->deferred_routed_out = reinterpret_cast<__nv_bfloat16*>(output->MutableDataRaw());
        decode_state_->deferred_routes = routes;
        decode_state_->deferred_tile_rows = tile_rows;
        auto* bridge = session_controller_ ? &session_controller_->SharedExpertBridge() : nullptr;
        const bool defer_to_shared_expert =
            overlap_shared_expert_ && !finalize_bias_gpu_ptr && (hidden_size_ & 7) == 0 && k_ <= 16 &&
            bridge != nullptr && bridge->IsEligibleRoutedOutput(output0_name_);
        if (defer_to_shared_expert) {
          ORT_RETURN_IF(bridge->Defer(stream, output->MutableDataRaw(), &QMoEOffload::LaunchDeferredMergeStatic,
                                      const_cast<QMoEOffload*>(this)) != 0,
                        "QMoEOffload failed to flush prior pending shared-expert bridge.");
        } else if (!finalize_bias_gpu_ptr && fuse_merge_finalize_ && (hidden_size_ & 7) == 0 && k_ <= 16) {
          ORT_RETURN_IF(LaunchDeferredMerge(stream, nullptr, 0) != 0,
                        "QMoEOffload fused merge+finalize launch failed.");
        } else {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMerge(
              reinterpret_cast<const __nv_bfloat16*>(wave_output),
              reinterpret_cast<const __nv_bfloat16*>(host_result), hit_flag,
              reinterpret_cast<__nv_bfloat16*>(contributions), routes, hidden_size_,
              tile_rows, static_cast<int>(k_), stream,
              decode_state_->doorbell_seq_dev, decode_state_->doorbell_done_host,
              peer_done_host_ptr, use_peer_decode ? n_peers : 0));
          ck::finalizeMoeRoutingKernelLauncher<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
              reinterpret_cast<const __nv_bfloat16*>(contributions),
              reinterpret_cast<__nv_bfloat16*>(output->MutableDataRaw()),
              finalize_bias_gpu_ptr ? reinterpret_cast<const __nv_bfloat16*>(route_bias) : nullptr,
              scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
              static_cast<int>(k_), routes, parallelism, false, stream);
        }
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMerge(
            reinterpret_cast<const half*>(wave_output),
            reinterpret_cast<const half*>(host_result), hit_flag,
            reinterpret_cast<half*>(contributions), routes, hidden_size_,
            tile_rows, static_cast<int>(k_), stream,
            decode_state_->doorbell_seq_dev, decode_state_->doorbell_done_host,
            peer_done_host_ptr, use_peer_decode ? n_peers : 0));
        ck::finalizeMoeRoutingKernelLauncher<half, half, half>(
            reinterpret_cast<const half*>(contributions),
            reinterpret_cast<half*>(output->MutableDataRaw()),
            finalize_bias_gpu_ptr ? reinterpret_cast<const half*>(route_bias) : nullptr,
            scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
            static_cast<int>(k_), routes, parallelism, false, stream);
      }
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      ORT_RETURN_IF_ERROR(record_slot_and_final_events());
      if (session_controller_) {
        cudaStream_t main_s = stream;
        invocation_rec->main_stream = stream;
        invocation_rec->has_main_stream = true;
        if (!is_capturing) {
          invocation_rec->drain_device = [this, main_s, invocation_rec]() -> common::Status {
            cudaError_t err = cudaStreamSynchronize(main_s);
            if (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host) {
              while (*decode_state_->doorbell_done_host < *decode_state_->doorbell_req_host &&
                     !async_failed_.load(std::memory_order_acquire)) {
                std::this_thread::yield();
              }
            }
            if (invocation_rec) {
              std::unique_lock<std::mutex> lk(invocation_rec->mutex);
              invocation_rec->cv.wait_for(lk, std::chrono::seconds(60), [&] {
                return invocation_rec->cpu_done || invocation_rec->failed ||
                       async_failed_.load(std::memory_order_acquire) ||
                       (decode_state_ && decode_state_->doorbell_done_host && decode_state_->doorbell_req_host &&
                        *decode_state_->doorbell_done_host >= *decode_state_->doorbell_req_host);
              });
            }
            if (err != cudaSuccess) {
              return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload doorbell stream sync failed: ", cudaGetErrorString(err));
            }
            if (async_failed_.load(std::memory_order_acquire)) {
              return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload doorbell CPU expert path failed: ", async_error_message_);
            }
            return common::Status::OK();
          };
        }
        session_controller_->RegisterInvocation(invocation_rec);
      }
      return Status::OK();
    }

    if (resident) {
      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadClassify(
          indices, eff_slot_table_dev, num_experts_, routes,
          compute_rows, hit_ids, hit_compact, hit_flag, stream, dummy_slot_index_,
          unit_scales, identity, nvfp4_mode_ ? static_cast<int>(k_) : 0,
          nullptr, nullptr, nullptr, 0,
          nullptr, nullptr, nullptr, tile_rows,
          false, nullptr, nullptr,
          (skip_tail_cold_only_ || d_active_rows != nullptr) ? scales : nullptr,
          skip_tail_cold_only_ ? min_expert_weight_ : 0.0f,
          static_cast<int>(k_), nullptr,
          nullptr, nullptr, 0, d_active_rows));
    } else {
      CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMetadata(unit_scales, identity, compute_rows, stream));
    }
    cudaStream_t callback_stream = stream;
    if (aux) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!aux_stream_) {
          int least_prio = 0, greatest_prio = 0;
          if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
            CUDA_RETURN_IF_ERROR(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, greatest_prio));
          } else {
            CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking));
          }
          CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&fork_event_, cudaEventDisableTiming));
          CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&join_event_, cudaEventDisableTiming));
        }
      }
      trace(qmoe::CallbackEvent::ForkEventRecordBegin);
      CUDA_RETURN_IF_ERROR(cudaEventRecord(fork_event_, stream));
      CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(aux_stream_, fork_event_, 0));
      trace(qmoe::CallbackEvent::ForkEventQueued, reinterpret_cast<uintptr_t>(fork_event_));
      aux_used = true;
      callback_stream = aux_stream_;
    }
    trace(qmoe::CallbackEvent::SourceD2HBegin);
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_indices, indices, SafeInt<size_t>(routes) * sizeof(int), cudaMemcpyDeviceToHost, callback_stream));
    if (phase) {
      if (phase->Location().device.Type() == OrtDevice::GPU) {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_phases, phase->Data<int8_t>(), tile_rows, cudaMemcpyDeviceToHost, callback_stream));
      } else {
        std::memcpy(host_phases, phase->Data<int8_t>(), tile_rows);
      }
    }
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_input, input->DataRaw(),
                                         SafeInt<size_t>(tile_rows) * hidden_size_ * elem_size, cudaMemcpyDeviceToHost, callback_stream));
    trace(qmoe::CallbackEvent::SourceD2HQueued, reinterpret_cast<uintptr_t>(callback_stream));
    if (resident && !aux) {
      ORT_RETURN_IF_ERROR(enqueue_hits());
    }
    AsyncTile* tile_ptr = nullptr;
    if (use_persistent_decode) {
      tile_ptr = decode_state_->tile.get();
      tile_ptr->node = this;
      tile_ptr->completed = completed;
      tile_ptr->invocation = invocation_rec;
      tile_ptr->tile_rows = tile_rows;
      tile_ptr->host_indices = host_indices;
      tile_ptr->host_phases = host_phases;
      tile_ptr->has_phases = false;
      tile_ptr->host_input = host_input;
      tile_ptr->host_result = host_result;
      tile_ptr->route_rows = nullptr;
      tile_ptr->route_calls = nullptr;
      tile_ptr->counts = nullptr;
      tile_ptr->timing = nullptr;
      tile_ptr->persistent = true;
      tile_ptr->staged_for_run_end = (session_controller_ != nullptr && !is_capturing);
    } else {
      owned = std::make_unique<AsyncTile>();
      owned->node = this;
      owned->completed = completed;
      owned->invocation = invocation_rec;
      owned->tile_rows = tile_rows;
      owned->host_indices = host_indices;
      owned->host_phases = host_phases;
      owned->has_phases = (phase != nullptr);
      owned->host_input = host_input;
      owned->host_result = host_result;
      owned->route_rows = route_rows;
      owned->route_calls = route_calls;
      owned->counts = counts;
      owned->pinned = std::move(pinned);
      owned->timing = trace_call ? callback_timing_.get() : nullptr;
      owned->trace_call = trace_call;
      owned->persistent = false;
      owned->staged_for_run_end = (session_controller_ != nullptr && !is_capturing);
      if (owned->timing) owned->timing->CallbacksQueued(trace_call, 1);
      tile_ptr = owned.get();
    }
    if (!is_capturing) {
      ++async_launched_seq_;
      ++callback_runs_;
      async_in_flight_.store(true, std::memory_order_release);
    }

    if (session_controller_ && !is_capturing) {
      cudaStream_t main_s = stream;
      cudaStream_t aux_s = aux_used ? aux_stream_ : nullptr;
      invocation_rec->drain_device = [this, main_s, aux_s]() -> common::Status {
        if (aux_s) {
          cudaError_t err = cudaStreamSynchronize(aux_s);
          if (err != cudaSuccess) {
            async_in_flight_.store(false, std::memory_order_release);
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload aux_stream sync failed: ", cudaGetErrorString(err));
          }
        }
        cudaError_t err = cudaStreamSynchronize(main_s);
        if (err != cudaSuccess) {
          async_in_flight_.store(false, std::memory_order_release);
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload compute stream sync failed: ", cudaGetErrorString(err));
        }
        return common::Status::OK();
      };
      session_controller_->RegisterInvocation(invocation_rec);
    }

    trace(qmoe::CallbackEvent::CallbackEnqueueBegin, reinterpret_cast<uintptr_t>(callback_stream));
    const auto cpu_status = cudaLaunchHostFunc(
        callback_stream,
        [](void* data) {
          auto* tile = static_cast<AsyncTile*>(data);
          const QMoEOffload* node = tile->node;
          if (tile->timing) {
            tile->timing->Record(tile->trace_call, qmoe::CallbackEvent::CallbackEnter);
            uint64_t phase_mask = 0;
            for (int row = 0; row < tile->tile_rows; ++row) {
              const int p = tile->has_phases ? static_cast<int>(tile->host_phases[row]) : 1;
              if (p >= 0 && p < 5) phase_mask |= uint64_t{1} << p;
            }
            tile->timing->Record(tile->trace_call, qmoe::CallbackEvent::InputReadyObserved, phase_mask);
          }
          try {
            node->RunAsyncCpu(*tile);
          } catch (const std::exception& ex) {
            node->async_error_message_ = ex.what();
            node->async_failed_.store(true, std::memory_order_release);
            if (tile->invocation) tile->invocation->MarkFailed(ex.what());
          } catch (...) {
            node->async_error_message_ = "Unknown exception in QMoEOffload CPU callback";
            node->async_failed_.store(true, std::memory_order_release);
            if (tile->invocation) tile->invocation->MarkFailed("Unknown exception in QMoEOffload CPU callback");
          }
          if (tile->timing) {
            tile->timing->Record(tile->trace_call, qmoe::CallbackEvent::CallbackExit);
            tile->timing->CallbackDone(tile->trace_call);
          }
          node->async_in_flight_.store(false, std::memory_order_release);
        },
        tile_ptr);
    trace(qmoe::CallbackEvent::CallbackEnqueueEnd);
    if (cpu_status != cudaSuccess) {
      if (owned && owned->timing) owned->timing->CallbackDone(trace_call);
      async_in_flight_.store(false, std::memory_order_release);
    }
    CUDA_RETURN_IF_ERROR(cpu_status);
    trace(qmoe::CallbackEvent::ResultH2DBegin);
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(resident ? static_cast<void*>(cpu_rows) : static_cast<void*>(contributions),
                                         host_result,
                                         SafeInt<size_t>(routes) * hidden_size_ * elem_size,
                                         cudaMemcpyHostToDevice, callback_stream));
    trace(qmoe::CallbackEvent::ResultH2DQueued);
    auto release = [](void* data) {
      std::unique_ptr<AsyncTile> tile(static_cast<AsyncTile*>(data));
      if (tile->timing) {
        tile->timing->Record(tile->trace_call, qmoe::CallbackEvent::ResultCopyReadyObserved);
        tile->timing->CallbackDone(tile->trace_call);
      }
      if (tile->invocation) tile->invocation->MarkCompleted();
      *tile->completed = true;
    };
    if (aux) {
      trace(qmoe::CallbackEvent::JoinEventRecordBegin);
      CUDA_RETURN_IF_ERROR(cudaEventRecord(join_event_, aux_stream_));
      trace(qmoe::CallbackEvent::JoinEventQueued, reinterpret_cast<uintptr_t>(join_event_));
      if (use_persistent_decode) {
        if (session_controller_ && !is_capturing) {
          cudaStream_t aux_s = aux_stream_;
          invocation_rec->main_stream = stream;
          invocation_rec->has_main_stream = true;
          invocation_rec->drain_device = [this, aux_s, invocation_rec]() -> common::Status {
            cudaError_t err = cudaStreamSynchronize(aux_s);
            invocation_rec->MarkCompleted();
            if (err != cudaSuccess) {
              async_in_flight_.store(false, std::memory_order_release);
              return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload aux_stream sync failed: ", cudaGetErrorString(err));
            }
            return common::Status::OK();
          };
        }
      } else if (session_controller_ && !owned->timing) {
        auto tile_holder = std::make_shared<std::unique_ptr<AsyncTile>>(std::move(owned));
        cudaStream_t aux_s = aux_stream_;
        cudaStream_t main_s = stream;
        const void* owner_scope = static_cast<const void*>(session_controller_.get());
        RegisterPendingAsyncTileRelease(owner_scope, aux_s, main_s, [tile_holder]() {
          if (tile_holder && *tile_holder) {
            if ((*tile_holder)->invocation) (*tile_holder)->invocation->MarkCompleted();
            *(*tile_holder)->completed = true;
            tile_holder->reset();
          }
        });
        invocation_rec->main_stream = stream;
        invocation_rec->has_main_stream = true;
        invocation_rec->drain_device = [this, owner_scope, aux_s, tile_holder]() -> common::Status {
          cudaError_t err = cudaStreamSynchronize(aux_s);
          if (tile_holder && *tile_holder) {
            if ((*tile_holder)->invocation) (*tile_holder)->invocation->MarkCompleted();
            *(*tile_holder)->completed = true;
            tile_holder->reset();
          }
          DrainPendingAsyncTileReleases(owner_scope, /*wait_streams=*/true);
          if (err != cudaSuccess) {
            async_in_flight_.store(false, std::memory_order_release);
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload aux_stream sync failed: ", cudaGetErrorString(err));
          }
          return common::Status::OK();
        };
      } else {
        if (owned->timing) owned->timing->CallbacksQueued(trace_call, 1);
        const auto release_status = cudaLaunchHostFunc(aux_stream_, release, owned.get());
        if (release_status != cudaSuccess && owned->timing) owned->timing->CallbackDone(trace_call);
        CUDA_RETURN_IF_ERROR(release_status);
        owned.release();
      }
      ORT_RETURN_IF_ERROR(enqueue_hits());
      if (finalize_bias_gpu_ptr) {
        if (is_bf16_) {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
              reinterpret_cast<const __nv_bfloat16*>(finalize_bias_gpu_ptr), indices, identity,
              reinterpret_cast<__nv_bfloat16*>(route_bias), routes, hidden_size_, num_experts_, stream));
        } else {
          CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
              reinterpret_cast<const half*>(finalize_bias_gpu_ptr), indices, identity,
              reinterpret_cast<half*>(route_bias), routes, hidden_size_, num_experts_, stream));
        }
      }
      trace(qmoe::CallbackEvent::MergeWaitBegin);
      CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, join_event_, 0));
      trace(qmoe::CallbackEvent::MergeWaitQueued);
    }
    if (resident) {
      trace(qmoe::CallbackEvent::MergeEnqueueBegin);
      if (is_bf16_) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMerge(
            reinterpret_cast<const __nv_bfloat16*>(wave_output),
            reinterpret_cast<const __nv_bfloat16*>(cpu_rows), hit_flag,
            reinterpret_cast<__nv_bfloat16*>(contributions), routes, hidden_size_,
            tile_rows, static_cast<int>(k_), stream));
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadMerge(
            reinterpret_cast<const half*>(wave_output),
            reinterpret_cast<const half*>(cpu_rows), hit_flag,
            reinterpret_cast<half*>(contributions), routes, hidden_size_,
            tile_rows, static_cast<int>(k_), stream));
      }
      trace(qmoe::CallbackEvent::MergeEnqueueEnd);
    }
    if (finalize_bias_gpu_ptr && !aux) {
      if (is_bf16_) {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
            reinterpret_cast<const __nv_bfloat16*>(finalize_bias_gpu_ptr), indices, identity,
            reinterpret_cast<__nv_bfloat16*>(route_bias), routes, hidden_size_, num_experts_, stream));
      } else {
        CUDA_RETURN_IF_ERROR(LaunchQMoEOffloadScatterBias(
            reinterpret_cast<const half*>(finalize_bias_gpu_ptr), indices, identity,
            reinterpret_cast<half*>(route_bias), routes, hidden_size_, num_experts_, stream));
      }
    }
    if (is_bf16_) {
      ck::finalizeMoeRoutingKernelLauncher<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
          reinterpret_cast<const __nv_bfloat16*>(contributions),
          reinterpret_cast<__nv_bfloat16*>(output->MutableDataRaw()),
          finalize_bias_gpu_ptr ? reinterpret_cast<const __nv_bfloat16*>(route_bias) : nullptr,
          scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
          static_cast<int>(k_), routes, parallelism, false, stream);
    } else {
      ck::finalizeMoeRoutingKernelLauncher<half, half, half>(
          reinterpret_cast<const half*>(contributions),
          reinterpret_cast<half*>(output->MutableDataRaw()),
          finalize_bias_gpu_ptr ? reinterpret_cast<const half*>(route_bias) : nullptr,
          scales, identity, nullptr, identity, nullptr, tile_rows, hidden_size_,
          static_cast<int>(k_), routes, parallelism, false, stream);
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    ORT_RETURN_IF_ERROR(record_slot_and_final_events());
    if (!aux && !use_persistent_decode) {
      CUDA_RETURN_IF_ERROR(cudaLaunchHostFunc(stream, release, owned.get()));
      owned.release();
    }
    trace(qmoe::CallbackEvent::CallEnqueueEnd);
    return Status::OK();
  };

  const Status status = enqueue();
  if (!status.IsOK()) {
    if (aux_used) cudaStreamSynchronize(aux_stream_);
    return status;
  }
  drain.Disarm();
  return Status::OK();
}

}  // namespace onnxruntime::contrib::cuda
