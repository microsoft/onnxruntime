// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/moe/moe_packed.h"
#include "contrib_ops/cuda/moe/moe_packed_routing.h"

#include <cuda.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__linux__) && !defined(__ANDROID__)
#include <sched.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "contrib_ops/cuda/llm/speculative_fold.h"
#include "contrib_ops/cuda/moe/decode_l2_prefetch.h"
#include "contrib_ops/cuda/moe/moe_packed_cpu.h"
#include "contrib_ops/cuda/moe/moe_packed_trellis.h"
#include "contrib_ops/cuda/moe/moe_packed_trellis_cpu.h"

#if ORT_MOE_PACKED_CPU_X86_64
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h>
#endif

#include "contrib_ops/cpu/moe/qmoe_shared_layout.h"
#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cpu/quantization/gguf_vec_dot_cpu.h"
#include "contrib_ops/cpu/quantization/trellis_quant.h"
#include "contrib_ops/cuda/moe/qmoe_background_services.h"
#include "contrib_ops/cuda/moe/qmoe_spin_pool.h"
#if defined(_WIN32)
#include <psapi.h>
#endif
#include "core/common/parse_string.h"
#include "core/common/safeint.h"
#include "core/framework/allocator.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_vmm_buffer.h"
#include "core/providers/cuda/decode_active_rows.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

#if ORT_MOE_PACKED_CPU_X86_64
namespace moe_packed_cpu {

bool CpuHasAvx512Vnni() noexcept {
  static const bool supported = [] {
#if defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    // ECX: FMA (12), OSXSAVE (27), AVX (28), F16C (29)
    constexpr int kLeaf1Ecx = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29);
    if ((info[2] & kLeaf1Ecx) != kLeaf1Ecx) return false;
    // The OS saves XMM (1), YMM (2), opmask (5), ZMM_Hi256 (6) and Hi16_ZMM (7) state.
    if ((_xgetbv(0) & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(info, 7, 0);
    // EBX: BMI2 (8), AVX512F (16), AVX512DQ (17), AVX512BW (30), AVX512VL (31); ECX: AVX512_VNNI (11)
    constexpr uint32_t kLeaf7Ebx = (1u << 8) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return (static_cast<uint32_t>(info[1]) & kLeaf7Ebx) == kLeaf7Ebx &&
           (static_cast<uint32_t>(info[2]) & (1u << 11)) != 0u;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("bmi2") &&
           __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
  }();
  return supported;
}

}  // namespace moe_packed_cpu
#endif  // ORT_MOE_PACKED_CPU_X86_64

namespace {
bool PackedTensorBytesFit(int64_t rows, int64_t columns, size_t element_bytes) {
  size_t row_bytes = 0;
  size_t bytes = 0;
  return rows >= 0 && columns >= 0 &&
         IAllocator::CalcMemSizeForArray(static_cast<size_t>(columns), element_bytes, &row_bytes) &&
         IAllocator::CalcMemSizeForArray(static_cast<size_t>(rows), row_bytes, &bytes) &&
         bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max());
}

size_t AlignUp256(size_t v) {
  return (v + 255u) & ~size_t{255u};
}

// Physical memory the OS can hand out without paging (including reclaimable file cache); 0 when unknown.
uint64_t AvailablePhysicalMemoryBytes() noexcept {
#if defined(_WIN32)
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  return GlobalMemoryStatusEx(&ms) ? static_cast<uint64_t>(ms.ullAvailPhys) : 0;
#else
#if defined(__linux__)
  if (FILE* f = std::fopen("/proc/meminfo", "r")) {
    char line[256];
    unsigned long long kb = 0;
    bool found = false;
    while (!found && std::fgets(line, sizeof(line), f) != nullptr) {
      found = std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1;
    }
    std::fclose(f);
    if (found) return static_cast<uint64_t>(kb) << 10;
  }
#endif
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = sysconf(_SC_AVPHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  return (pages > 0 && page_size > 0) ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size) : 0;
#else
  return 0;
#endif
#endif
}

std::mutex& NodeCpuQ8ModeMutex() {
  static std::mutex m;
  return m;
}

std::map<const void*, int>& NodeCpuQ8ModeMap() {
  static std::map<const void*, int> m;
  return m;
}

int ParseOptionalQ8Mode(const std::string& raw) {
  if (raw.empty()) return -1;
  if (raw == "0" || raw == "false" || raw == "FALSE" || raw == "False" ||
      raw == "off" || raw == "OFF" || raw == "Off") {
    return 0;
  }
  return 1;
}

void SetNodeCpuQ8Mode(const void* node, int mode) {
  std::lock_guard<std::mutex> lk(NodeCpuQ8ModeMutex());
  NodeCpuQ8ModeMap()[node] = mode;
}

int GetNodeCpuQ8Mode(const void* node) {
  std::lock_guard<std::mutex> lk(NodeCpuQ8ModeMutex());
  const auto& m = NodeCpuQ8ModeMap();
  const auto it = m.find(node);
  return (it == m.end()) ? -1 : it->second;
}

void EraseNodeCpuQ8Mode(const void* node) {
  std::lock_guard<std::mutex> lk(NodeCpuQ8ModeMutex());
  NodeCpuQ8ModeMap().erase(node);
}

// The environment variable `name` as an integer clamped to [lo, hi] (text that is not a number reads as 0), or `def`
// when it is not set.
int EnvIntOrDefault(const char* name, int def, int lo, int hi) {
  const std::string v = GetEnvironmentVar(name);
  if (v.empty()) return def;
  return std::clamp(std::atoi(v.c_str()), lo, hi);
}

// Session config entries of the offload decode path. Each overrides the environment variable named after it (upper
// case with the ORT_ prefix, e.g. ORT_MOE_PACKED_CPU_WIDE_ROWS). An entry with an invalid value fails session
// initialization; the entries only apply to nodes whose experts are offloaded (session.moe.offload.mode).
//
// "1": a CPU expert that three to eight rows of a decode window route to decodes its weights once for all of them
// instead of once per two or four rows. Results are unchanged. Default "0".
constexpr const char* kCpuWideRowsConfig = "ep.cuda.moe_packed_cpu_wide_rows";
// "1": promotions can move a hot expert into a slot that another compatible layer of the session lends. Applies to
// adaptive layers with VMM device and pinned host expert banks and more than 32 resident slots, without tail
// substitution or a minimum expert weight. Default "0".
constexpr const char* kCrossLayerConfig = "ep.cuda.moe_packed_cross_layer";
// "pooled": layers that lend slots share their spare pinned host slots; "legacy" (default) keeps each layer's spares to
// itself, which limits the slots it can lend. Only matters with ep.cuda.moe_packed_cross_layer.
constexpr const char* kSlotPolicyConfig = "ep.cuda.moe_packed_slot_policy";
// Expert promotions per decode step, an integer in [0, 256]; 0 disables promotions. Default 16.
constexpr const char* kPromoMaxConfig = "ep.cuda.moe_packed_promo_max";
// Expert promotions per layer and decode step, an integer in [0, 64]; 0 disables promotions. Default 2.
constexpr const char* kPromoPerLayerConfig = "ep.cuda.moe_packed_promo_per_layer";
// The rate in GB/s at which promotion copies are issued, an integer in [1, 1024]: 512 KiB chunks issued at most this
// fast while a decode replay runs and the CPU experts are idle. Default 48, about 1.7 times the 28 GB/s of the PCIe
// 4.0 x16 link on which it was tuned: a window's chunks then finish early in the next CPU expert step instead of
// leaving the link idle. A rate well above the link's moves more of the copies into the CPU expert steps, which then
// share the host DRAM bandwidth with them.
constexpr const char* kPromoPaceGbpsConfig = "ep.cuda.moe_packed_promo_pace_gbps";
// "1": the first run reads in every page of the pinned host expert slabs, and a background thread reads in the mapped
// pages of each cold expert without a pinned copy, so the CPU experts do not page-fault in decode. Default "0".
constexpr const char* kHostVmmPrefaultConfig = "ep.cuda.moe_packed_host_vmm_prefault";
// Microseconds that idle CPU expert workers spin before they sleep, an integer in [0, 1000000]. Default 2000. The
// sessions of a process that use the same number of CPU expert threads share one pool, which spins for the longest
// time any of them asks for.
constexpr const char* kCpuSpinUsConfig = "ep.cuda.moe_packed_cpu_spin_us";
// "1": while the GPU waits for a layer's CPU experts, a side stream prefetches into L2 the weights that the session
// reads before its next MoE layer. Default "0".
constexpr const char* kL2PrefetchConfig = "ep.cuda.moe_packed_l2_prefetch";
// "highest": on Windows the CPU expert threads (the pool's workers, the doorbell and the prefill split workers) run at
// THREAD_PRIORITY_HIGHEST, so other threads do not preempt them on their cores; "normal" (default) leaves them at
// normal priority. At the raised priority they preempt the host application's normal-priority threads on those cores,
// so only a process that dedicates them to inference should ask for it. The threads serve every session of the process,
// so they stay raised once any session asked (or with ORT_QMOE_CPU_THREAD_PRIORITY=highest).
constexpr const char* kCpuThreadPriorityConfig = "ep.cuda.moe_packed_cpu_thread_priority";
// "1": the CPU experts of an EXL3 node quantize their inputs to int8 per 128 values and decode the trellis with
// AVX-VNNI when the CPU has it, about 1.7 times as fast as the fp32 kernel. The int8 inputs add about 0.6% relative
// RMS error to each projection, so CPU and GPU experts no longer agree to fp32 rounding. Default "0".
constexpr const char* kExl3CpuInt8Config = "ep.cuda.moe_packed_exl3_cpu_int8";

bool ResolveOnOff(const OpKernelInfo& info, const char* key, bool env_value) {
  const std::optional<std::string> value = info.GetConfigOptions().GetConfigEntry(key);
  if (!value.has_value()) return env_value;
  ORT_ENFORCE(*value == "0" || *value == "1", key, " must be \"0\" or \"1\", got \"", *value, "\"");
  return *value == "1";
}

int ResolveInt(const OpKernelInfo& info, const char* key, int env_value, int lo, int hi) {
  const std::optional<std::string> value = info.GetConfigOptions().GetConfigEntry(key);
  if (!value.has_value()) return env_value;
  int parsed = 0;
  ORT_ENFORCE(TryParseStringWithClassicLocale(*value, parsed) && parsed >= lo && parsed <= hi, key,
              " must be an integer in [", lo, ", ", hi, "], got \"", *value, "\"");
  return parsed;
}

// The settings of a node: each session config entry when the session has it, else the environment variable with the
// parsing it always had, else the default.
MoEPackedSessionSettings ResolveMoEPackedSessionSettings(const OpKernelInfo& info) {
  using Settings = MoEPackedSessionSettings;
  Settings s;
  s.cpu_wide_rows = ResolveOnOff(info, kCpuWideRowsConfig, GetEnvironmentVar("ORT_MOE_PACKED_CPU_WIDE_ROWS") == "1");
  s.cross_layer = ResolveOnOff(info, kCrossLayerConfig, GetEnvironmentVar("ORT_MOE_PACKED_CROSS_LAYER") == "1");
  if (const std::optional<std::string> policy = info.GetConfigOptions().GetConfigEntry(kSlotPolicyConfig)) {
    ORT_ENFORCE(*policy == "legacy" || *policy == "pooled", kSlotPolicyConfig,
                " must be \"legacy\" or \"pooled\", got \"", *policy, "\"");
    s.pooled_host_spares = *policy == "pooled";
  } else {
    s.pooled_host_spares = GetEnvironmentVar("ORT_MOE_PACKED_SLOT_POLICY") == "pooled";
  }
  s.promos_per_step = ResolveInt(
      info, kPromoMaxConfig, EnvIntOrDefault("ORT_MOE_PACKED_PROMO_MAX", Settings::kDefaultPromosPerStep, 0, 256), 0,
      256);
  s.promos_per_layer = ResolveInt(
      info, kPromoPerLayerConfig,
      EnvIntOrDefault("ORT_MOE_PACKED_PROMO_PER_LAYER", Settings::kDefaultPromosPerLayer, 0, 64), 0, 64);
  s.promo_pace_gbps = ResolveInt(
      info, kPromoPaceGbpsConfig,
      EnvIntOrDefault("ORT_MOE_PACKED_PROMO_PACE_GBPS", Settings::kDefaultPromoPaceGbps, 1, 1024), 1, 1024);
  s.host_vmm_prefault =
      ResolveOnOff(info, kHostVmmPrefaultConfig, GetEnvironmentVar("ORT_MOE_PACKED_HOST_VMM_PREFAULT") == "1");
  int env_spin_us = Settings::kDefaultCpuSpinUs;
  const std::string spin = GetEnvironmentVar("ORT_MOE_PACKED_CPU_SPIN_US");
  if (!spin.empty()) static_cast<void>(TryParseStringWithClassicLocale(spin, env_spin_us));
  s.cpu_spin_us = ResolveInt(info, kCpuSpinUsConfig, std::clamp(env_spin_us, 0, 1000000), 0, 1000000);
  s.l2_prefetch = ResolveOnOff(info, kL2PrefetchConfig,
                               ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_L2_PREFETCH", 0) != 0);
  s.exl3_cpu_int8 =
      ResolveOnOff(info, kExl3CpuInt8Config, GetEnvironmentVar("ORT_MOE_PACKED_EXL3_CPU_INT8") == "1");
  if (const std::optional<std::string> priority = info.GetConfigOptions().GetConfigEntry(kCpuThreadPriorityConfig)) {
    ORT_ENFORCE(*priority == "normal" || *priority == "highest", kCpuThreadPriorityConfig,
                " must be \"normal\" or \"highest\", got \"", *priority, "\"");
    s.raise_cpu_thread_priority = *priority == "highest";
  }
  return s;
}

// Round-to-nearest-even BF16 bits. NaN keeps its sign and is forced quiet so that truncation cannot turn it into
// infinity, and rounding cannot carry it into the sign bit.
inline uint16_t FloatToBf16Bits(float x) {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float RoundBf16Scalar(float x) {
  const uint32_t bits = static_cast<uint32_t>(FloatToBf16Bits(x)) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Rounds to the activation type with round-to-nearest-even at the points where the CUDA kernels store T: gate/up
// dot products, the SwiGLU output, and each route's FC2 output. Both BF16 and FP16 overflow to infinity as on the GPU.
inline float RoundToActivationType(float x, bool is_bf16) {
  return is_bf16 ? RoundBf16Scalar(x) : MLFloat16(x).ToFloat();
}

#if ORT_MOE_PACKED_CPU_X86_64
bool UseAvx2CpuKernels() {
  static const bool use_avx2 = qmoe_shared::CpuHasAvx2FmaF16c();
  return use_avx2;
}

bool UseAvx512VnniCpuKernels() {
  static const bool use_avx512 = moe_packed_cpu::CpuHasAvx512Vnni();
  return use_avx512;
}

void QuantizeRowQ8BestCpu(const float* x, int K, gguf_quant::GgufQ8Block* out_q8) noexcept {
  if (UseAvx512VnniCpuKernels()) {
    moe_packed_cpu::QuantizeRowQ8Avx512(x, K, out_q8);
    return;
  }
  if (UseAvx2CpuKernels()) {
    moe_packed_cpu::QuantizeRowQ8Avx2(x, K, out_q8);
    return;
  }
  gguf_quant::QuantizeRowQ8Cpu(x, K, out_q8);
}

float VecDotRowQ8BestCpu(int type, const uint8_t* row, const gguf_quant::GgufQ8Block* x_q8, int K) noexcept {
  float out = 0.0f;
  if (UseAvx512VnniCpuKernels() && moe_packed_cpu::VecDotRowQ8Avx512(type, row, x_q8, K, &out)) {
    return out;
  }
  if (UseAvx2CpuKernels() && moe_packed_cpu::VecDotRowQ8Avx2Entry(type, row, x_q8, K, &out)) {
    return out;
  }
  return gguf_quant::VecDotGgufRowQ8Cpu(type, row, x_q8, K);
}

void VecDotRow4xQ8BestCpu(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                          const gguf_quant::GgufQ8Block* x_q8, int K, float* out4) noexcept {
  if (UseAvx512VnniCpuKernels() && moe_packed_cpu::VecDotRow4xQ8Avx512(type, r0, r1, r2, r3, x_q8, K, out4)) {
    return;
  }
  if (UseAvx2CpuKernels() && moe_packed_cpu::VecDotRow4xQ8Avx2Entry(type, r0, r1, r2, r3, x_q8, K, out4)) {
    return;
  }
  gguf_quant::VecDotGgufRow4xQ8Cpu(type, r0, r1, r2, r3, x_q8, K, out4);
}

void VecDotRow4xQ8Batch2BestCpu(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                int K, float* out4_a, float* out4_b) noexcept {
  if (UseAvx512VnniCpuKernels() &&
      moe_packed_cpu::VecDotRow4xQ8Batch2Avx512(type, r0, r1, r2, r3, x_qa, x_qb, K, out4_a, out4_b)) {
    return;
  }
  if (UseAvx2CpuKernels() &&
      moe_packed_cpu::VecDotRow4xQ8Batch2Avx2Entry(type, r0, r1, r2, r3, x_qa, x_qb, K, out4_a, out4_b)) {
    return;
  }
  gguf_quant::VecDotGgufRow4xQ8Batch2Cpu(type, r0, r1, r2, r3, x_qa, x_qb, K, out4_a, out4_b);
}

void VecDotRow4xQ8Batch4BestCpu(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                const gguf_quant::GgufQ8Block* x_qc, const gguf_quant::GgufQ8Block* x_qd,
                                int K, float* out4_a, float* out4_b, float* out4_c, float* out4_d) noexcept {
  if (UseAvx512VnniCpuKernels() &&
      moe_packed_cpu::VecDotRow4xQ8Batch4Avx512(type, r0, r1, r2, r3, x_qa, x_qb, x_qc, x_qd, K,
                                                out4_a, out4_b, out4_c, out4_d)) {
    return;
  }
  if (UseAvx2CpuKernels() &&
      moe_packed_cpu::VecDotRow4xQ8Batch4Avx2Entry(type, r0, r1, r2, r3, x_qa, x_qb, x_qc, x_qd, K,
                                                   out4_a, out4_b, out4_c, out4_d)) {
    return;
  }
  gguf_quant::VecDotGgufRow4xQ8Batch4Cpu(type, r0, r1, r2, r3, x_qa, x_qb, x_qc, x_qd, K,
                                         out4_a, out4_b, out4_c, out4_d);
}

// Four rows against eight activations (x8[i] -> out8[i][0..3]); one decode of the weights on AVX-512 VNNI.
void VecDotRow4xQ8Batch8BestCpu(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                const gguf_quant::GgufQ8Block* const* x8, int K, float* const* out8) noexcept {
  if (UseAvx512VnniCpuKernels() && moe_packed_cpu::VecDotRow4xQ8Batch8Avx512(type, r0, r1, r2, r3, x8, K, out8)) {
    return;
  }
  VecDotRow4xQ8Batch4BestCpu(type, r0, r1, r2, r3, x8[0], x8[1], x8[2], x8[3], K, out8[0], out8[1], out8[2], out8[3]);
  VecDotRow4xQ8Batch4BestCpu(type, r0, r1, r2, r3, x8[4], x8[5], x8[6], x8[7], K, out8[4], out8[5], out8[6], out8[7]);
}

// Four rows against 3..8 activations with one weight decode: the rows' dot products with x[0..n), padded with x[n-1].
void VecDotRow4xQ8WideBestCpu(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                              const gguf_quant::GgufQ8Block* const* x, int n, int K, float (*out)[4]) noexcept {
  const gguf_quant::GgufQ8Block* xs[8];
  float* outs[8];
  float pad[8][4];
  const int width = n <= 4 ? 4 : 8;
  for (int m = 0; m < width; ++m) {
    xs[m] = x[std::min(m, n - 1)];
    outs[m] = m < n ? out[m] : pad[m];
  }
  if (width == 4) {
    VecDotRow4xQ8Batch4BestCpu(type, r0, r1, r2, r3, xs[0], xs[1], xs[2], xs[3], K, outs[0], outs[1], outs[2], outs[3]);
  } else {
    VecDotRow4xQ8Batch8BestCpu(type, r0, r1, r2, r3, xs, K, outs);
  }
}

void VecDotRow8xQ8BestCpu(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                          const uint8_t* r4, const uint8_t* r5, const uint8_t* r6, const uint8_t* r7,
                          const gguf_quant::GgufQ8Block* x_q8, int K, float* out8,
                          const moe_packed_cpu::RowPrefetch* pf = nullptr) noexcept {
  if (UseAvx512VnniCpuKernels() &&
      moe_packed_cpu::VecDotRow8xQ8Avx512(type, r0, r1, r2, r3, r4, r5, r6, r7, x_q8, K, out8, pf)) {
    return;
  }
  VecDotRow4xQ8BestCpu(type, r0, r1, r2, r3, x_q8, K, out8 + 0);
  VecDotRow4xQ8BestCpu(type, r4, r5, r6, r7, x_q8, K, out8 + 4);
}

void VecDotRow8xQ8Batch2BestCpu(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                const uint8_t* r4, const uint8_t* r5, const uint8_t* r6, const uint8_t* r7,
                                const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                int K, float* out8_a, float* out8_b,
                                const moe_packed_cpu::RowPrefetch* pf = nullptr) noexcept {
  if (UseAvx512VnniCpuKernels() &&
      moe_packed_cpu::VecDotRow8xQ8Batch2Avx512(type, r0, r1, r2, r3, r4, r5, r6, r7, x_qa, x_qb, K, out8_a, out8_b,
                                                pf)) {
    return;
  }
  VecDotRow4xQ8Batch2BestCpu(type, r0, r1, r2, r3, x_qa, x_qb, K, out8_a + 0, out8_b + 0);
  VecDotRow4xQ8Batch2BestCpu(type, r4, r5, r6, r7, x_qa, x_qb, K, out8_a + 4, out8_b + 4);
}

void VecDotGateUpRow2xQ8BestCpu(int gate_type, const uint8_t* g0, const uint8_t* g1,
                                int up_type, const uint8_t* u0, const uint8_t* u1,
                                const gguf_quant::GgufQ8Block* x_q8, int K,
                                float* out_g2, float* out_u2) noexcept {
  if (gate_type == up_type) {
    float out4[4];
    VecDotRow4xQ8BestCpu(gate_type, g0, g1, u0, u1, x_q8, K, out4);
    out_g2[0] = out4[0];
    out_g2[1] = out4[1];
    out_u2[0] = out4[2];
    out_u2[1] = out4[3];
    return;
  }
  out_g2[0] = VecDotRowQ8BestCpu(gate_type, g0, x_q8, K);
  out_g2[1] = VecDotRowQ8BestCpu(gate_type, g1, x_q8, K);
  out_u2[0] = VecDotRowQ8BestCpu(up_type, u0, x_q8, K);
  out_u2[1] = VecDotRowQ8BestCpu(up_type, u1, x_q8, K);
}

void VecDotGateUpRow2xQ8Batch2BestCpu(int gate_type, const uint8_t* g0, const uint8_t* g1,
                                      int up_type, const uint8_t* u0, const uint8_t* u1,
                                      const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                      int K, float* g2_a, float* u2_a, float* g2_b, float* u2_b) noexcept {
  if (gate_type == up_type) {
    float out4_a[4], out4_b[4];
    VecDotRow4xQ8Batch2BestCpu(gate_type, g0, g1, u0, u1, x_qa, x_qb, K, out4_a, out4_b);
    g2_a[0] = out4_a[0];
    g2_a[1] = out4_a[1];
    u2_a[0] = out4_a[2];
    u2_a[1] = out4_a[3];
    g2_b[0] = out4_b[0];
    g2_b[1] = out4_b[1];
    u2_b[0] = out4_b[2];
    u2_b[1] = out4_b[3];
    return;
  }
  VecDotGateUpRow2xQ8BestCpu(gate_type, g0, g1, up_type, u0, u1, x_qa, K, g2_a, u2_a);
  VecDotGateUpRow2xQ8BestCpu(gate_type, g0, g1, up_type, u0, u1, x_qb, K, g2_b, u2_b);
}

void VecDotGateUpRow2xQ8Batch4BestCpu(int gate_type, const uint8_t* g0, const uint8_t* g1,
                                      int up_type, const uint8_t* u0, const uint8_t* u1,
                                      const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                      const gguf_quant::GgufQ8Block* x_qc, const gguf_quant::GgufQ8Block* x_qd,
                                      int K, float* g2_a, float* u2_a, float* g2_b, float* u2_b,
                                      float* g2_c, float* u2_c, float* g2_d, float* u2_d) noexcept {
  if (gate_type == up_type) {
    float out4_a[4], out4_b[4], out4_c[4], out4_d[4];
    VecDotRow4xQ8Batch4BestCpu(gate_type, g0, g1, u0, u1, x_qa, x_qb, x_qc, x_qd, K,
                               out4_a, out4_b, out4_c, out4_d);
    g2_a[0] = out4_a[0];
    g2_a[1] = out4_a[1];
    u2_a[0] = out4_a[2];
    u2_a[1] = out4_a[3];
    g2_b[0] = out4_b[0];
    g2_b[1] = out4_b[1];
    u2_b[0] = out4_b[2];
    u2_b[1] = out4_b[3];
    g2_c[0] = out4_c[0];
    g2_c[1] = out4_c[1];
    u2_c[0] = out4_c[2];
    u2_c[1] = out4_c[3];
    g2_d[0] = out4_d[0];
    g2_d[1] = out4_d[1];
    u2_d[0] = out4_d[2];
    u2_d[1] = out4_d[3];
    return;
  }
  VecDotGateUpRow2xQ8Batch2BestCpu(gate_type, g0, g1, up_type, u0, u1, x_qa, x_qb, K, g2_a, u2_a, g2_b, u2_b);
  VecDotGateUpRow2xQ8Batch2BestCpu(gate_type, g0, g1, up_type, u0, u1, x_qc, x_qd, K, g2_c, u2_c, g2_d, u2_d);
}
#endif

// Dot product of one GGUF quantized row against R activation vectors x_rows[0..R-1].
void GgufDotRowCpu(
    const uint8_t* down_row,
    int down_type,
    int K,
    const float* const* inter_rows,
    int R,
    float* down_dots) {
#if ORT_MOE_PACKED_CPU_X86_64
  if (UseAvx2CpuKernels() && moe_packed_cpu::GgufDotRowAvx2(down_row, down_type, K, inter_rows, R, down_dots)) {
    return;
  }
#endif
  // FC2 passes K = inter_size, which kMoEPackedMaxHiddenSize does not bound.
  alignas(32) float stack_buf[kMoEPackedMaxHiddenSize];
  std::unique_ptr<float[]> heap_buf;
  float* buf_d = stack_buf;
  if (K > kMoEPackedMaxHiddenSize) {
    heap_buf = std::make_unique<float[]>(static_cast<size_t>(K));
    buf_d = heap_buf.get();
  }
  gguf_quant::DequantizeGgufRowCpu(down_row, down_type, K, buf_d);
  for (int r = 0; r < R; ++r) {
    float sd = 0.0f;
    const float* xr = inter_rows[r];
    for (int k = 0; k < K; ++k) {
      sd += buf_d[k] * xr[k];
    }
    down_dots[r] = sd;
  }
}

// Dot products of one (gate_row, up_row) pair against R token activation vectors x_rows[0..R-1].
void GgufDualDotRowCpu(
    const uint8_t* gate_row,
    const uint8_t* up_row,
    int gate_type,
    int up_type,
    int K,
    const float* const* x_rows,
    int R,
    float* gate_dots,
    float* up_dots) {
#if ORT_MOE_PACKED_CPU_X86_64
  if (gate_type == up_type && UseAvx2CpuKernels() &&
      moe_packed_cpu::GgufDualDotRowAvx2(gate_row, up_row, gate_type, K, x_rows, R, gate_dots, up_dots)) {
    return;
  }
#endif
  GgufDotRowCpu(gate_row, gate_type, K, x_rows, R, gate_dots);
  GgufDotRowCpu(up_row, up_type, K, x_rows, R, up_dots);
}

// Dot products of two adjacent (gate_row, up_row) channel pairs against R token activation vectors.
void GgufDualDot2ChCpu(
    const uint8_t* gate_row0,
    const uint8_t* up_row0,
    const uint8_t* gate_row1,
    const uint8_t* up_row1,
    int gate_type,
    int up_type,
    int K,
    const float* const* x_rows,
    int R,
    float* gate_dots0,
    float* up_dots0,
    float* gate_dots1,
    float* up_dots1) {
#if ORT_MOE_PACKED_CPU_X86_64
  if (gate_type == up_type && UseAvx2CpuKernels() &&
      moe_packed_cpu::GgufDualDot2ChAvx2(gate_row0, up_row0, gate_row1, up_row1, gate_type, K, x_rows, R,
                                         gate_dots0, up_dots0, gate_dots1, up_dots1)) {
    return;
  }
#endif
  GgufDualDotRowCpu(gate_row0, up_row0, gate_type, up_type, K, x_rows, R, gate_dots0, up_dots0);
  GgufDualDotRowCpu(gate_row1, up_row1, gate_type, up_type, K, x_rows, R, gate_dots1, up_dots1);
}

// Lock-free CCD/physical-core-pinned parallel pool backed by qmoe::SpinPoolRegistry.
class MoEPackedParallelPool {
 public:
  static MoEPackedParallelPool& Instance() {
    static MoEPackedParallelPool pool;
    return pool;
  }

  // Resolve once per node, like QMoE, rather than per ParallelFor: std::thread::hardware_concurrency() reads sysfs on
  // Linux, and the decode path that the GPU waits for runs two ParallelFor calls per layer.
  static int ResolveThreads(int32_t policy_threads = 0) {
    if (policy_threads > 0) {
      return static_cast<int>(policy_threads);
    }
    const int phys = qmoe::DiscoverPhysicalCoreCount();
    const int def_t = std::clamp<int>(phys > 0 ? phys : 16, 4, 40);
    const std::string env_s = GetEnvironmentVar("ORT_QMOE_SHARED_CPU_THREADS");
    int t = def_t;
    if (!env_s.empty()) {
      static_cast<void>(TryParseStringWithClassicLocale(env_s, t));
    }
    return std::clamp(t, 1, 256);
  }

  int CpuForWorker(int threads, int worker_idx) {
    return Pool(threads).CpuForWorker(worker_idx);
  }

  // Sessions with the same thread count share a pool, which spins for the longest time any of them asks for
  // (ep.cuda.moe_packed_cpu_spin_us). A pool built later starts with that time.
  void RequestSpinUs(int threads, int spin_us) {
    std::lock_guard<std::mutex> lock(spin_mutex_);
    const auto [it, first] = requested_spin_us_.try_emplace(threads, spin_us);
    if (!first) it->second = std::max(it->second, spin_us);
    if (qmoe::SpinPool* pool = registry_.Find(threads)) pool->SetSpinDurationUs(it->second);
  }

  template <typename Fn>
  void ParallelFor(int threads, int num_tasks, Fn&& fn) {
    if (num_tasks <= 0) return;
    if (num_tasks == 1 || threads <= 1) {
      for (int i = 0; i < num_tasks; ++i) {
        fn(i);
      }
      return;
    }
    auto task_fn = [&](ptrdiff_t idx) { fn(static_cast<int>(idx)); };
    Pool(threads).ParallelFor(static_cast<ptrdiff_t>(num_tasks), task_fn, 1);
  }

  void Shutdown() noexcept {
    registry_.Shutdown();
    std::lock_guard<std::mutex> lock(spin_mutex_);
    requested_spin_us_.clear();
  }

 private:
  MoEPackedParallelPool() = default;
  ~MoEPackedParallelPool() = default;

  qmoe::SpinPool& Pool(int threads) {
    // Idle workers spin before they sleep: a decode cycle leaves them idle between target windows (drafting and host
    // work), and a sleeping pool delays the next window's first layer.
    bool built = false;
    qmoe::SpinPool& pool = registry_.GetOrCreate(threads, [&built](int n) {
      built = true;
      return std::make_unique<qmoe::SpinPool>(n, MoEPackedSessionSettings::kDefaultCpuSpinUs);
    });
    if (built) {
      std::lock_guard<std::mutex> lock(spin_mutex_);
      const auto it = requested_spin_us_.find(threads);
      if (it != requested_spin_us_.end()) pool.SetSpinDurationUs(it->second);
    }
    return pool;
  }

  qmoe::SpinPoolRegistry registry_;
  std::mutex spin_mutex_;
  std::unordered_map<int, int> requested_spin_us_;
};

// The L3 cache domains (CCDs on Ryzen) of the CPU expert pool's participants. Lines one domain's cores prefetch are of
// no use to another domain's cores, so the fused cold-expert step gives each domain its own share of every phase and
// lets it take another domain's items only once its own run out.
struct MoEPackedCpuDomains {
  static constexpr int kMaxDomains = 8;
  int count{1};
  int workers[kMaxDomains]{};
  std::vector<int8_t> cpu_domain;  // logical processor (processor group 0 on Windows) -> domain, or -1

  // The domain of the calling thread; the pool pins its participants, so this is stable within a job.
  int Current() const noexcept {
    if (count <= 1) return 0;
#if defined(_WIN32)
    const size_t cpu = GetCurrentProcessorNumber();
#elif defined(__linux__) && !defined(__ANDROID__)
    const int c = sched_getcpu();
    if (c < 0) return 0;
    const size_t cpu = static_cast<size_t>(c);
#else
    const size_t cpu = cpu_domain.size();
#endif
    return cpu < cpu_domain.size() && cpu_domain[cpu] >= 0 ? cpu_domain[cpu] : 0;
  }

  // Splits [0, n) into contiguous per-domain ranges proportional to the domains' workers.
  int RangeBegin(int domain, int n) const noexcept {
    int total = 0, before = 0;
    for (int d = 0; d < count; ++d) {
      total += workers[d];
      if (d < domain) before += workers[d];
    }
    return total > 0 ? static_cast<int>((static_cast<int64_t>(n) * before + total / 2) / total) : 0;
  }

  // A domain's share of one expert in the fused cold-expert step: gate/up channels in 32-channel chunks
  // [chunk0, chunk1) and down columns in 16-column items [item0, item1).
  static constexpr int kChunkCh = 32;
  static constexpr int kItemCols = 16;
  void Share(int domain, int inter_size, int hidden_size, int* chunk0, int* chunk1, int* item0, int* item1) const {
    const int chunks = inter_size / kChunkCh;
    const int items = (hidden_size + kItemCols - 1) / kItemCols;
    *chunk0 = RangeBegin(domain, chunks);
    *chunk1 = RangeBegin(domain + 1, chunks);
    *item0 = RangeBegin(domain, items);
    *item1 = RangeBegin(domain + 1, items);
  }

  // A key per logical processor identifying its L3 cache, or an empty table when unknown.
  static std::vector<int64_t> DiscoverL3Keys() {
    std::vector<int64_t> keys;
#if defined(_WIN32)
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &bytes);
    if (bytes == 0) return keys;
    std::vector<uint8_t> buf(bytes);
    if (!GetLogicalProcessorInformationEx(
            RelationCache, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &bytes)) {
      return keys;
    }
    keys.assign(sizeof(KAFFINITY) * 8, -1);
    int64_t next_key = 0;
    for (size_t offset = 0; offset < bytes;) {
      const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + offset);
      if (info->Size == 0) break;
      if (info->Relationship == RelationCache && info->Cache.Level == 3 && info->Cache.GroupCount >= 1 &&
          info->Cache.GroupMasks[0].Group == 0) {
        for (size_t bit = 0; bit < keys.size(); ++bit) {
          if ((info->Cache.GroupMasks[0].Mask >> bit) & 1) keys[bit] = next_key;
        }
        ++next_key;
      }
      offset += info->Size;
    }
#elif defined(__linux__) && !defined(__ANDROID__)
    for (int cpu = 0; cpu < 4096; ++cpu) {
      const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
      if (!std::ifstream(base + "/topology/core_id")) break;
      std::ifstream level_in(base + "/cache/index3/level");
      std::ifstream shared_in(base + "/cache/index3/shared_cpu_list");
      int level = 0;
      int64_t first = -1;
      keys.push_back((level_in >> level) && level == 3 && (shared_in >> first) ? first : -1);
    }
#endif
    return keys;
  }

  // The domains of the `threads` participants of the CPU expert pool (one domain when any of them is unknown).
  static MoEPackedCpuDomains Build(int threads, const std::vector<int>& participant_cpus) {
    MoEPackedCpuDomains d;
    d.workers[0] = std::max(threads, 1);
    const std::vector<int64_t> keys = DiscoverL3Keys();
    if (keys.empty() || static_cast<int>(participant_cpus.size()) != threads) return d;
    std::vector<int64_t> domain_keys;
    int workers[kMaxDomains]{};
    std::vector<int8_t> cpu_domain(keys.size(), -1);
    for (const int cpu : participant_cpus) {
      if (cpu < 0 || static_cast<size_t>(cpu) >= keys.size() || keys[static_cast<size_t>(cpu)] < 0) return d;
      const int64_t key = keys[static_cast<size_t>(cpu)];
      auto it = std::find(domain_keys.begin(), domain_keys.end(), key);
      if (it == domain_keys.end()) {
        if (static_cast<int>(domain_keys.size()) == kMaxDomains) return d;
        domain_keys.push_back(key);
        it = domain_keys.end() - 1;
      }
      ++workers[it - domain_keys.begin()];
    }
    for (size_t cpu = 0; cpu < keys.size(); ++cpu) {
      const auto it = std::find(domain_keys.begin(), domain_keys.end(), keys[cpu]);
      if (it != domain_keys.end()) cpu_domain[cpu] = static_cast<int8_t>(it - domain_keys.begin());
    }
    d.count = static_cast<int>(domain_keys.size());
    std::copy(workers, workers + kMaxDomains, d.workers);
    d.cpu_domain = std::move(cpu_domain);
    return d;
  }

  // Built once per participant count from the pool's pinned processors.
  static const MoEPackedCpuDomains& ForThreads(int threads) {
    static std::mutex mu;
    static std::map<int, std::unique_ptr<MoEPackedCpuDomains>> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto& slot = cache[threads];
    if (!slot) {
      std::vector<int> cpus;
      for (int i = 0; i < threads; ++i) cpus.push_back(MoEPackedParallelPool::Instance().CpuForWorker(threads, i));
      slot = std::make_unique<MoEPackedCpuDomains>(Build(threads, cpus));
    }
    return *slot;
  }
};

// Dynamic CUDA Driver VMM loader for segmented MoEPacked GPU expert banks so tail slots can be returned on demand
// when elastic KV caches grow to ultra-long contexts (>36K..256K) without recapturing CUDA graphs.
struct CuVmmDriverApi {
  using FnCuInit = CUresult (*)(unsigned int);
  using FnCuDeviceGet = CUresult (*)(CUdevice*, int);
  using FnCuDeviceGetAttribute = CUresult (*)(int*, CUdevice_attribute, CUdevice);
  using FnCuMemGetAllocationGranularity = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  using FnCuMemAddressReserve = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  using FnCuMemAddressFree = CUresult (*)(CUdeviceptr, size_t);
  using FnCuMemCreate = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
  using FnCuMemRelease = CUresult (*)(CUmemGenericAllocationHandle);
  using FnCuMemMap = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  using FnCuMemUnmap = CUresult (*)(CUdeviceptr, size_t);
  using FnCuMemSetAccess = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

  FnCuInit p_cuInit{nullptr};
  FnCuDeviceGet p_cuDeviceGet{nullptr};
  FnCuDeviceGetAttribute p_cuDeviceGetAttribute{nullptr};
  FnCuMemGetAllocationGranularity p_cuMemGetAllocationGranularity{nullptr};
  FnCuMemAddressReserve p_cuMemAddressReserve{nullptr};
  FnCuMemAddressFree p_cuMemAddressFree{nullptr};
  FnCuMemCreate p_cuMemCreate{nullptr};
  FnCuMemRelease p_cuMemRelease{nullptr};
  FnCuMemMap p_cuMemMap{nullptr};
  FnCuMemUnmap p_cuMemUnmap{nullptr};
  FnCuMemSetAccess p_cuMemSetAccess{nullptr};
  bool available{false};

  static const CuVmmDriverApi& Instance() noexcept {
    static const CuVmmDriverApi api = []() {
      CuVmmDriverApi a{};
#if defined(_WIN32)
      // The CUDA runtime has already loaded the driver from System32; never search other directories.
      HMODULE mod = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
      auto sym = [&](const char* name) -> void* {
        return mod ? reinterpret_cast<void*>(GetProcAddress(mod, name)) : nullptr;
      };
#else
      void* mod = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
      auto sym = [&](const char* name) -> void* {
        return mod ? dlsym(mod, name) : nullptr;
      };
#endif
      a.p_cuInit = reinterpret_cast<FnCuInit>(sym("cuInit"));
      a.p_cuDeviceGet = reinterpret_cast<FnCuDeviceGet>(sym("cuDeviceGet"));
      a.p_cuDeviceGetAttribute = reinterpret_cast<FnCuDeviceGetAttribute>(sym("cuDeviceGetAttribute"));
      a.p_cuMemGetAllocationGranularity =
          reinterpret_cast<FnCuMemGetAllocationGranularity>(sym("cuMemGetAllocationGranularity"));
      a.p_cuMemAddressReserve = reinterpret_cast<FnCuMemAddressReserve>(sym("cuMemAddressReserve"));
      a.p_cuMemAddressFree = reinterpret_cast<FnCuMemAddressFree>(sym("cuMemAddressFree"));
      a.p_cuMemCreate = reinterpret_cast<FnCuMemCreate>(sym("cuMemCreate"));
      a.p_cuMemRelease = reinterpret_cast<FnCuMemRelease>(sym("cuMemRelease"));
      a.p_cuMemMap = reinterpret_cast<FnCuMemMap>(sym("cuMemMap"));
      a.p_cuMemUnmap = reinterpret_cast<FnCuMemUnmap>(sym("cuMemUnmap"));
      a.p_cuMemSetAccess = reinterpret_cast<FnCuMemSetAccess>(sym("cuMemSetAccess"));
      a.available = a.p_cuInit && a.p_cuDeviceGet && a.p_cuDeviceGetAttribute &&
                    a.p_cuMemGetAllocationGranularity && a.p_cuMemAddressReserve &&
                    a.p_cuMemAddressFree && a.p_cuMemCreate && a.p_cuMemRelease &&
                    a.p_cuMemMap && a.p_cuMemUnmap && a.p_cuMemSetAccess &&
                    (a.p_cuInit(0) == CUDA_SUCCESS);
      return a;
    }();
    return api;
  }
};

class VmmSegmentedBank {
 public:
  VmmSegmentedBank() = default;
  ~VmmSegmentedBank() { Release(); }
  VmmSegmentedBank(const VmmSegmentedBank&) = delete;
  VmmSegmentedBank& operator=(const VmmSegmentedBank&) = delete;

  bool Allocate(int device_id, size_t bytes) noexcept {
    Release();
    if (bytes == 0) return false;
    const auto& api = CuVmmDriverApi::Instance();
    if (!api.available) return false;

    CUdevice cudev = 0;
    if (api.p_cuDeviceGet(&cudev, device_id) != CUDA_SUCCESS) return false;
    int vmm_supported = 0;
    if (api.p_cuDeviceGetAttribute(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cudev) !=
            CUDA_SUCCESS ||
        vmm_supported == 0) {
      return false;
    }

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;

    size_t gran = 0;
    if (api.p_cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        gran == 0) {
      return false;
    }
    const size_t aligned_total = ((bytes + gran - 1) / gran) * gran;
    const size_t total_pages = aligned_total / gran;
    if (total_pages == 0) return false;

    // Split into 1 core span (50%) + up to 8 fine 2-MiB-granular elastic tail spans (6.25% each):
    // <=1,296 total handles across all 144 MoEPacked banks (zero Windows WDDM handle overhead),
    // minimal alignment padding, and fine-grained ~110 MiB incremental VMM borrow/restore steps.
    span_plan_.clear();
    if (total_pages <= 8) {
      span_plan_.push_back(total_pages);
    } else {
      const size_t core_pages = std::max<size_t>(1, total_pages / 2);
      span_plan_.push_back(core_pages);
      size_t rem_pages = total_pages - core_pages;
      constexpr size_t kTailSpans = 8;
      for (size_t s = 0; s < kTailSpans && rem_pages > 0; ++s) {
        const size_t rem_slots = kTailSpans - s;
        const size_t p = (rem_pages + rem_slots - 1) / rem_slots;
        span_plan_.push_back(p);
        rem_pages -= p;
      }
    }

    CUdeviceptr va = 0;
    if (api.p_cuMemAddressReserve(&va, aligned_total, gran, 0, 0) != CUDA_SUCCESS || va == 0) {
      return false;
    }
    device_id_ = device_id;
    gran_ = gran;
    reserved_bytes_ = aligned_total;
    mapped_bytes_ = 0;
    base_va_ = va;
    spans_.reserve(span_plan_.size());

    if (!GrowToBytes(aligned_total) || mapped_bytes_ < aligned_total) {
      Release();
      return false;
    }
    return true;
  }

  // Maps additional planned spans up to `target_bytes` at their fixed virtual offsets.
  bool GrowToBytes(size_t target_bytes) noexcept {
    if (base_va_ == 0 || gran_ == 0) return false;
    const size_t clamped = std::min(target_bytes, reserved_bytes_);
    if (mapped_bytes_ >= clamped) return true;
    const auto& api = CuVmmDriverApi::Instance();
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id_;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_id_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    while (spans_.size() < span_plan_.size() && mapped_bytes_ < clamped) {
      const size_t span_idx = spans_.size();
      const size_t span_len = span_plan_[span_idx] * gran_;
      const size_t cur_off = mapped_bytes_;
      CUmemGenericAllocationHandle h = 0;
      if (api.p_cuMemCreate(&h, span_len, &prop, 0) != CUDA_SUCCESS) {
        return false;
      }
      const CUdeviceptr off_va = base_va_ + static_cast<CUdeviceptr>(cur_off);
      if (api.p_cuMemMap(off_va, span_len, 0, h, 0) != CUDA_SUCCESS) {
        static_cast<void>(api.p_cuMemRelease(h));
        return false;
      }
      if (api.p_cuMemSetAccess(off_va, span_len, &access, 1) != CUDA_SUCCESS) {
        static_cast<void>(api.p_cuMemUnmap(off_va, span_len));
        static_cast<void>(api.p_cuMemRelease(h));
        return false;
      }
      spans_.push_back({cur_off, span_len, h});
      mapped_bytes_ += span_len;
    }
    return mapped_bytes_ >= clamped;
  }

  // Unmaps and frees trailing physical spans strictly above `used_bytes`, returning the bytes freed.
  size_t ShrinkToUsedBytes(size_t used_bytes) noexcept {
    if (base_va_ == 0 || spans_.empty()) return 0;
    const auto& api = CuVmmDriverApi::Instance();
    size_t freed = 0;
    while (!spans_.empty() && spans_.back().offset >= used_bytes) {
      const Span sp = spans_.back();
      const CUdeviceptr off_va = base_va_ + static_cast<CUdeviceptr>(sp.offset);
      static_cast<void>(api.p_cuMemUnmap(off_va, sp.length));
      static_cast<void>(api.p_cuMemRelease(sp.handle));
      spans_.pop_back();
      mapped_bytes_ = (mapped_bytes_ >= sp.length) ? (mapped_bytes_ - sp.length) : 0;
      freed += sp.length;
    }
    return freed;
  }

  size_t ReclaimableBytes(size_t used_bytes) const noexcept {
    size_t bytes = 0;
    for (auto it = spans_.rbegin(); it != spans_.rend() && it->offset >= used_bytes; ++it) {
      bytes += it->length;
    }
    return bytes;
  }

  void Release() noexcept {
    if (base_va_ == 0) return;
    const auto& api = CuVmmDriverApi::Instance();
    for (const auto& sp : spans_) {
      const CUdeviceptr off_va = base_va_ + static_cast<CUdeviceptr>(sp.offset);
      static_cast<void>(api.p_cuMemUnmap(off_va, sp.length));
      static_cast<void>(api.p_cuMemRelease(sp.handle));
    }
    spans_.clear();
    span_plan_.clear();
    static_cast<void>(api.p_cuMemAddressFree(base_va_, reserved_bytes_));
    base_va_ = 0;
    gran_ = 0;
    reserved_bytes_ = 0;
    mapped_bytes_ = 0;
  }

  uint8_t* Data() const noexcept { return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(base_va_)); }
  bool Active() const noexcept { return base_va_ != 0; }
  size_t MappedBytes() const noexcept { return mapped_bytes_; }
  size_t ReservedBytes() const noexcept { return reserved_bytes_; }

 private:
  struct Span {
    size_t offset{0};
    size_t length{0};
    CUmemGenericAllocationHandle handle{0};
  };
  int device_id_{0};
  CUdeviceptr base_va_{0};
  size_t gran_{0};
  size_t reserved_bytes_{0};
  size_t mapped_bytes_{0};
  std::vector<size_t> span_plan_;
  std::vector<Span> spans_;
};

struct MoEPackedVmmWeights {
  VmmSegmentedBank gate;
  VmmSegmentedBank up;
  VmmSegmentedBank down;
};

// Shared 2 GiB Host-NUMA CUDA Driver VMM slab allocator (`CU_MEM_LOCATION_TYPE_HOST_NUMA`) for page-locked,
// 2-MiB huge-page cold-expert complements. Eliminates CPU std::memcpy during prefill wave streaming and async
// decode promotion while keeping Host RSS compact by discarding duplicate mmap file views after upload.
class HostVmmSlabPool {
 public:
  static constexpr size_t kSlabPieceBytes = size_t{2} << 30;
  static constexpr size_t kMinTailSlabBytes = size_t{256} << 20;

  static HostVmmSlabPool& Instance() noexcept {
    static HostVmmSlabPool pool;
    return pool;
  }

  uint8_t* SubAlloc(int device_id, size_t bytes) noexcept {
#if !defined(CUDA_VERSION) || CUDA_VERSION < 13000
    static_cast<void>(device_id);
    static_cast<void>(bytes);
    return nullptr;
#else
    if (bytes == 0) return nullptr;
    const std::string env_s = GetEnvironmentVar("ORT_MOE_PACKED_ENABLE_HOST_VMM");
    if (env_s == "0") return nullptr;
    const size_t aligned = AlignUp256(bytes);
    std::lock_guard<std::mutex> lk(mu_);
    if (failed_) return nullptr;
    for (auto& slab : slabs_) {
      if (slab.device_id == device_id && slab.used + aligned <= slab.mapped) {
        uint8_t* p = slab.base + slab.used;
        slab.used += aligned;
        return p;
      }
    }
    const size_t min_need = ((aligned + (size_t{2} << 20) - 1) / (size_t{2} << 20)) * (size_t{2} << 20);
    size_t want = std::max<size_t>(kSlabPieceBytes, min_need);
#if defined(_WIN32)
    // On Windows, CU_MEM_ALLOCATION_TYPE_PINNED consumes both non-pageable physical RAM and system commit charge
    // (ullAvailPageFile); reserve generous headroom for mapped engrams, DFlash2, KV, and BFC arenas so load never OOMs.
    constexpr uint64_t kWinPhysFloor = uint64_t{10} << 30;
    constexpr uint64_t kWinCommitFloor = uint64_t{8} << 30;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms) ||
        ms.ullAvailPhys < min_need + kWinPhysFloor ||
        ms.ullAvailPageFile < min_need + kWinCommitFloor) {
      return nullptr;
    }
    if (ms.ullAvailPhys < want + kWinPhysFloor || ms.ullAvailPageFile < want + kWinCommitFloor) {
      const size_t fallback = std::max<size_t>(kMinTailSlabBytes, min_need);
      if (ms.ullAvailPhys < fallback + kWinPhysFloor || ms.ullAvailPageFile < fallback + kWinCommitFloor) {
        return nullptr;
      }
      want = fallback;
    }
#else
    constexpr uint64_t kHostHeadroomFloor = uint64_t{3584} << 20;  // 3.5 GiB OS floor
    const uint64_t avail_phys = AvailablePhysicalMemoryBytes();
    if (avail_phys < min_need + kHostHeadroomFloor) {
      return nullptr;
    }
    if (avail_phys < want + (6ULL << 30)) {
      const size_t fallback = std::max<size_t>(kMinTailSlabBytes, min_need);
      if (avail_phys < fallback + kHostHeadroomFloor) {
        return nullptr;
      }
      want = fallback;
    }
#endif
    const auto& api = CuVmmDriverApi::Instance();
    if (!api.available) {
      failed_ = true;
      return nullptr;
    }
    CUdevice cudev = 0;
    int host_vmm_ok = 0;
    int numa_node = -1;
    if (api.p_cuDeviceGet(&cudev, device_id) != CUDA_SUCCESS ||
        api.p_cuDeviceGetAttribute(&host_vmm_ok, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cudev) != CUDA_SUCCESS ||
        host_vmm_ok == 0 ||
        api.p_cuDeviceGetAttribute(&numa_node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cudev) != CUDA_SUCCESS) {
      failed_ = true;
      return nullptr;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = (numa_node < 0) ? 0 : numa_node;
    size_t gran = 0;
    if (api.p_cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
      failed_ = true;
      return nullptr;
    }
    const size_t total = ((want + gran - 1) / gran) * gran;
    CUdeviceptr va = 0;
    if (api.p_cuMemAddressReserve(&va, total, gran, 0, 0) != CUDA_SUCCESS || va == 0) {
      failed_ = true;
      return nullptr;
    }
    CUmemGenericAllocationHandle h = 0;
    if (api.p_cuMemCreate(&h, total, &prop, 0) != CUDA_SUCCESS) {
      static_cast<void>(api.p_cuMemAddressFree(va, total));
      failed_ = true;
      return nullptr;
    }
    if (api.p_cuMemMap(va, total, 0, h, 0) != CUDA_SUCCESS) {
      static_cast<void>(api.p_cuMemRelease(h));
      static_cast<void>(api.p_cuMemAddressFree(va, total));
      failed_ = true;
      return nullptr;
    }
    static_cast<void>(api.p_cuMemRelease(h));
    CUmemAccessDesc access[2]{};
    access[0].location = prop.location;
    access[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[1].location.id = device_id;
    access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (api.p_cuMemSetAccess(va, total, access, 2) != CUDA_SUCCESS) {
      static_cast<void>(api.p_cuMemUnmap(va, total));
      static_cast<void>(api.p_cuMemAddressFree(va, total));
      failed_ = true;
      return nullptr;
    }
    uint8_t* base_ptr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(va));
    slabs_.push_back({device_id, va, base_ptr, total, aligned});
    return base_ptr;
#endif
  }

  void ReleaseAll() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const auto& api = CuVmmDriverApi::Instance();
    for (const auto& s : slabs_) {
      static_cast<void>(api.p_cuMemUnmap(s.va, s.mapped));
      static_cast<void>(api.p_cuMemAddressFree(s.va, s.mapped));
    }
    slabs_.clear();
    failed_ = false;
  }

  // The cold-expert slabs' pages are locked in RAM, but a trimmed working set (the session trims it once it has
  // loaded) still drops their CPU page-table entries, and the CPU experts then soft-fault every 4 KiB page of an expert
  // the first time a decode step reads it, with all workers waiting on the working-set lock. With host VMM prefault
  // (ep.cuda.moe_packed_host_vmm_prefault) the first run raises the working-set minimum to keep them, touches every
  // page once on the CPU expert pool, and locks the slabs where the mapping allows it.
  template <typename ParallelFor>
  void PrefaultOnce(ParallelFor&& parallel_for) noexcept {
    static std::once_flag once;
    std::call_once(once, [&] {
      std::vector<std::pair<uint8_t*, size_t>> spans;
      size_t total = 0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& s : slabs_) {
          spans.emplace_back(s.base, s.used);
          total += s.used;
        }
      }
      if (spans.empty()) return;
      const auto t0 = std::chrono::steady_clock::now();
      bool quota = false;
      size_t locked = 0;
      unsigned long quota_error = 0, lock_error = 0;
#if defined(_WIN32)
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
      SIZE_T min_ws = 0, max_ws = 0;
      DWORD flags = 0;
      if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min_ws, &max_ws, &flags)) {
        const SIZE_T margin = SIZE_T{1} << 30;
        const SIZE_T new_min = min_ws + static_cast<SIZE_T>(total) + margin;
        const SIZE_T new_max = std::max<SIZE_T>(max_ws, new_min + margin);
        quota = SetProcessWorkingSetSizeEx(GetCurrentProcess(), new_min, new_max,
                                           QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE) != 0;
        if (!quota) quota_error = GetLastError();
      }
#endif
      constexpr size_t kPiece = size_t{64} << 20;
      std::vector<std::pair<uint8_t*, size_t>> pieces;
      for (const auto& [base, bytes] : spans) {
        for (size_t off = 0; off < bytes; off += kPiece) pieces.emplace_back(base + off, std::min(kPiece, bytes - off));
      }
      std::atomic<uint32_t> sink{0};
      parallel_for(static_cast<int>(pieces.size()), [&](int i) {
        const volatile uint8_t* p = pieces[static_cast<size_t>(i)].first;
        uint32_t acc = 0;
        for (size_t off = 0; off < pieces[static_cast<size_t>(i)].second; off += 4096) acc += p[off];
        sink.fetch_add(acc, std::memory_order_relaxed);
      });
#if defined(_WIN32)
      for (const auto& [base, bytes] : spans) {
        if (VirtualLock(base, bytes)) {
          locked += bytes;
        } else if (lock_error == 0) {
          lock_error = GetLastError();
        }
      }
#endif
      std::fprintf(stderr,
                   "MoEPacked host VMM prefault: %zu MiB in %lld ms, working-set minimum %s (error %lu), VirtualLock "
                   "%zu MiB (error %lu, checksum %u)\n",
                   total >> 20,
                   static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                              std::chrono::steady_clock::now() - t0)
                                              .count()),
                   quota ? "raised" : "unchanged", quota_error, locked >> 20, lock_error, sink.load() & 1u);
    });
  }

 private:
  struct Slab {
    int device_id{0};
    CUdeviceptr va{0};
    uint8_t* base{nullptr};
    size_t mapped{0};
    size_t used{0};
  };
  std::mutex mu_;
  std::vector<Slab> slabs_;
  bool failed_{false};
};

// A cold expert without a pinned host copy is computed from the model file's mapping. The session trims the working
// set after loading, and elastic KV reclaim and promotions keep turning GPU experts into such experts, so the CPU
// experts would take ~500 page faults (~2 ms) the first time they read one. With host VMM prefault
// (ep.cuda.moe_packed_host_vmm_prefault) these experts are queued here, and a background thread reads their pages in
// ahead of the decode steps.
class MappedExpertWarmer {
 public:
  static MappedExpertWarmer& Instance() {
    static MappedExpertWarmer* warmer = new MappedExpertWarmer();  // the thread outlives static destruction
    return *warmer;
  }
  void Warm(const uint8_t* gate, size_t gate_bytes, const uint8_t* up, size_t up_bytes, const uint8_t* down,
            size_t down_bytes) {
    {
      Ranges ranges;
      ranges[0] = {gate, gate_bytes};
      ranges[1] = {up, up_bytes};
      ranges[2] = {down, down_bytes};
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push_back(ranges);
      if (!thread_.joinable()) thread_ = std::thread([this] { Loop(); });
    }
    cv_.notify_one();
  }

 private:
  using Ranges = std::array<std::pair<const uint8_t*, size_t>, 3>;
  void Loop() {
    qmoe::NameCurrentThread("moepacked-warm");
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    for (;;) {
      Ranges item;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !queue_.empty(); });
        item = queue_.front();
        queue_.pop_front();
      }
#if defined(_WIN32)
      WIN32_MEMORY_RANGE_ENTRY entries[3];
      ULONG_PTR n_entries = 0;
      for (int i = 0; i < 3; ++i) {
        // Zero-length entries (relu2 experts have no up bytes) would fail the whole call.
        if (item[i].first != nullptr && item[i].second > 0) {
          entries[n_entries++] = {const_cast<uint8_t*>(item[i].first), item[i].second};
        }
      }
      if (n_entries > 0) static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), n_entries, entries, 0));
#endif
      for (const auto& [p, bytes] : item) ReadPagesIn(p, bytes);
    }
  }
  // Faults in the pages of [p, p + bytes) through calls that fail, instead of faulting the process, when the range is
  // no longer mapped: a session releases its weights before its kernels, and ranges can still be queued then.
  static void ReadPagesIn(const uint8_t* p, size_t bytes) noexcept {
    if (p == nullptr || bytes == 0) return;
#if defined(_WIN32)
    const HANDLE self = GetCurrentProcess();
    for (size_t off = 0; off < bytes; off += 4096) {
      uint8_t byte = 0;
      if (!ReadProcessMemory(self, p + off, &byte, 1, nullptr)) return;
    }
#else
    const long page_size = sysconf(_SC_PAGESIZE);
    const uintptr_t page = page_size > 0 ? static_cast<uintptr_t>(page_size) : 4096;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(p) & ~(page - 1);
    void* const start = reinterpret_cast<void*>(begin);
    const size_t length = static_cast<size_t>(reinterpret_cast<uintptr_t>(p) + bytes - begin);
#if defined(MADV_POPULATE_READ)
    // Linux 5.14+ fills the page tables; older kernels reject the advice.
    if (madvise(start, length, MADV_POPULATE_READ) == 0 || errno != EINVAL) return;
#endif
    static_cast<void>(madvise(start, length, MADV_WILLNEED));
#endif
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Ranges> queue_;
  std::thread thread_;
};

// Process-wide registry of page-locked, GPU-UVA-mapped (`cudaHostRegisterMapped | cudaHostRegisterReadOnly`) spans
// over cold GGUF expert file mappings. Zero extra host RAM is allocated: cold pages of the existing mmap are pinned
// in-place (within a safe physical RAM ceiling) so prefill waves DMA directly without CPU std::memcpy and decode
// splits cold experts across GPU PCIe Gen 5 UVA + 15-core CPU DDR5 simultaneously.
class MoEPackedColdUvaRegistry {
 public:
  struct Span {
    uintptr_t lo{0};
    uintptr_t hi{0};
    uintptr_t dev_lo{0};
    int refs{0};
  };

  static MoEPackedColdUvaRegistry& Instance() {
    static MoEPackedColdUvaRegistry reg;
    return reg;
  }

  bool AcquireSpan(uintptr_t p0, uintptr_t p1, uintptr_t* out_dev_p0) noexcept {
    if (p1 <= p0 || !out_dev_p0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    EnsureBudgetInitializedLocked();
    for (auto& sp : spans_) {
      if (sp.lo <= p0 && p1 <= sp.hi) {
        ++sp.refs;
        *out_dev_p0 = sp.dev_lo + (p0 - sp.lo);
        return true;
      }
      if (sp.lo < p1 && p0 < sp.hi) {
        // Partial overlap with an already-registered span from an adjacent tensor boundary: skip cleanly.
        return false;
      }
    }
    const size_t len = static_cast<size_t>(p1 - p0);
    if (used_bytes_ + len > budget_bytes_) {
      return false;
    }
#if defined(_WIN32)
    // Every cudaHostRegister consumes Windows system commit charge (ullAvailPageFile) alongside WDDM VRAM backing;
    // preserve >=7.5 GiB commit headroom for post-target DFlash2, KV, and BFC allocations.
    MEMORYSTATUSEX live_ms{};
    live_ms.dwLength = sizeof(live_ms);
    if (!GlobalMemoryStatusEx(&live_ms) ||
        live_ms.ullAvailPhys <= (10ULL << 30) + len ||
        live_ms.ullAvailPageFile <= (7680ULL << 20) + len) {
      return false;
    }
#endif
    unsigned int flags = cudaHostRegisterMapped | cudaHostRegisterReadOnly;
    cudaError_t rc = cudaHostRegister(reinterpret_cast<void*>(p0), len, flags);
    if (rc != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      rc = cudaHostRegister(reinterpret_cast<void*>(p0), len, cudaHostRegisterMapped);
      if (rc != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return false;
      }
    }
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, reinterpret_cast<void*>(p0), 0) != cudaSuccess || dev_ptr == nullptr) {
      static_cast<void>(cudaGetLastError());
      static_cast<void>(cudaHostUnregister(reinterpret_cast<void*>(p0)));
      return false;
    }
    spans_.push_back({p0, p1, reinterpret_cast<uintptr_t>(dev_ptr), 1});
    used_bytes_ += len;
    *out_dev_p0 = reinterpret_cast<uintptr_t>(dev_ptr);
    return true;
  }

  void ReleaseSpan(uintptr_t p0, uintptr_t p1) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < spans_.size(); ++i) {
      auto& sp = spans_[i];
      if (sp.lo <= p0 && p1 <= sp.hi) {
        if (--sp.refs <= 0) {
          static_cast<void>(cudaHostUnregister(reinterpret_cast<void*>(sp.lo)));
          const size_t len = static_cast<size_t>(sp.hi - sp.lo);
          used_bytes_ = (used_bytes_ >= len) ? (used_bytes_ - len) : 0;
          spans_.erase(spans_.begin() + static_cast<ptrdiff_t>(i));
        }
        return;
      }
    }
  }

 private:
  void EnsureBudgetInitializedLocked() noexcept {
    if (budget_init_) return;
    budget_init_ = true;
    const std::string env_s = GetEnvironmentVar("ORT_MOE_PACKED_PINNED_COLD_GIB");
    if (!env_s.empty()) {
      const double gib = std::atof(env_s.c_str());
      budget_bytes_ = (gib > 0.0) ? static_cast<size_t>(gib * static_cast<double>(1ULL << 30)) : 0;
      return;
    }
    budget_bytes_ = 0;
  }

  std::mutex mu_;
  bool budget_init_{false};
  size_t budget_bytes_{0};
  size_t used_bytes_{0};
  std::vector<Span> spans_;
};

}  // namespace

// Prefill double-buffered wave staging shared by the MoEPacked layers on one CUDA device. All members are guarded by
// `mu`. Device memory, streams and events belong to `device_id`.
struct MoEPackedSharedPrefillWaveStaging {
  static constexpr int kWaveExperts = 32;
  static constexpr int kMaxExperts = 512;
  std::mutex mu;
  int device_id{-1};
  size_t bank_bytes{0};
  uint8_t* pinned_bank[2]{nullptr, nullptr};
  uint8_t* gpu_bank[2]{nullptr, nullptr};
  cudaStream_t copy_stream{nullptr};
  cudaEvent_t h2d_done[2]{nullptr, nullptr};
  cudaEvent_t compute_done[2]{nullptr, nullptr};
  bool bank_in_flight[2]{false, false};
  // Recorded on the caller stream after the last asynchronous read of the shared pinned route buffers.
  cudaEvent_t last_use_done{nullptr};
  cudaEvent_t exp_counts_ready{nullptr};
  bool last_use_pending{false};
  int32_t* pinned_topk_idx{nullptr};
  float* pinned_topk_scales{nullptr};
  int32_t* pinned_res_sorted_routes{nullptr};
  MoEPackedTile* pinned_res_tiles{nullptr};
  int32_t* pinned_res_num_tiles{nullptr};
  int32_t* pinned_exp_counts{nullptr};
  int32_t* pinned_sorted_routes[2]{nullptr, nullptr};
  MoEPackedTile* pinned_tiles[2]{nullptr, nullptr};
  int32_t* pinned_num_tiles[2]{nullptr, nullptr};
  float* pinned_wave_gu_scales[2]{nullptr, nullptr};
  float* pinned_wave_dn_scales[2]{nullptr, nullptr};
  struct WaveVarMeta {
    const uint8_t* gate_ptrs[kWaveExperts];
    const uint8_t* up_ptrs[kWaveExperts];
    const uint8_t* down_ptrs[kWaveExperts];
    uint8_t gate_bits[kWaveExperts];
    uint8_t down_bits[kWaveExperts];
  };
  WaveVarMeta* pinned_wave_var_meta[2]{nullptr, nullptr};
  int32_t* d_wave_sorted_routes[2]{nullptr, nullptr};
  MoEPackedTile* d_wave_tiles[2]{nullptr, nullptr};
  int32_t* d_wave_num_tiles[2]{nullptr, nullptr};
  float* d_wave_gu_scales[2]{nullptr, nullptr};
  float* d_wave_dn_scales[2]{nullptr, nullptr};
  WaveVarMeta* d_wave_var_meta[2]{nullptr, nullptr};
  int32_t* d_exp_counts{nullptr};
  size_t pinned_route_cap{0};
  size_t device_route_cap{0};
  size_t bank_accounted_pinned_bytes{0};
  std::shared_ptr<CudaDeviceMemoryBudget> bank_session_pinned_budget;
  size_t route_accounted_pinned_bytes{0};
  std::shared_ptr<CudaDeviceMemoryBudget> route_session_pinned_budget;

  ~MoEPackedSharedPrefillWaveStaging() = default;

  static size_t MaxTilesForRoutes(size_t max_routes) {
    return max_routes / 8 + 512;
  }

  // Pinned bytes of the routing buffers sized for max_routes, excluding the expert banks.
  static size_t RoutePinnedBytes(size_t max_routes) {
    if (max_routes == 0) return 0;
    const size_t tile_bytes = MaxTilesForRoutes(max_routes) * sizeof(MoEPackedTile);
    return max_routes * (sizeof(int32_t) + sizeof(float)) +
           3 * (max_routes * sizeof(int32_t) + tile_bytes + sizeof(int32_t)) +
           4 * static_cast<size_t>(kWaveExperts) * sizeof(float) +
           2 * sizeof(WaveVarMeta) +
           static_cast<size_t>(kMaxExperts) * sizeof(int32_t);
  }

  // Device bytes of the double-buffered per-wave routing metadata buffers sized for max_routes.
  static size_t WaveRouteDeviceBytes(size_t max_routes) {
    if (max_routes == 0) return 0;
    const size_t tile_bytes = MaxTilesForRoutes(max_routes) * sizeof(MoEPackedTile);
    return 2 * (max_routes * sizeof(int32_t) + tile_bytes + sizeof(int32_t)) +
           4 * static_cast<size_t>(kWaveExperts) * sizeof(float) +
           2 * sizeof(WaveVarMeta) +
           static_cast<size_t>(kMaxExperts) * sizeof(int32_t);
  }

  size_t AccountedBytesFor(const std::shared_ptr<CudaDeviceMemoryBudget>& sess_pinned) const noexcept {
    if (!sess_pinned) return 0;
    size_t total = 0;
    if (bank_session_pinned_budget == sess_pinned) total += bank_accounted_pinned_bytes;
    if (route_session_pinned_budget == sess_pinned) total += route_accounted_pinned_bytes;
    return total;
  }

  template <typename P>
  static bool FreeHostChecked(P*& ptr) noexcept {
    bool ok = true;
    if (ptr != nullptr) {
      ok = (cudaFreeHost(ptr) == cudaSuccess);
      ptr = nullptr;
    }
    return ok;
  }

  void FreeBanks() {
    bool all_ok = true;
    for (int b = 0; b < 2; ++b) {
      if (!FreeHostChecked(pinned_bank[b])) all_ok = false;
      if (gpu_bank[b]) {
        cudaFree(gpu_bank[b]);
        gpu_bank[b] = nullptr;
      }
    }
    if (bank_accounted_pinned_bytes > 0) {
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      if (bank_session_pinned_budget) bank_session_pinned_budget->BeginFree(bank_accounted_pinned_bytes);
      if (host_ledger) host_ledger->BeginFreeAllocated(bank_accounted_pinned_bytes);
      if (host_ledger) host_ledger->FinishFreeAllocated(bank_accounted_pinned_bytes, all_ok);
      if (bank_session_pinned_budget) bank_session_pinned_budget->FinishFree(bank_accounted_pinned_bytes, all_ok);
      bank_accounted_pinned_bytes = 0;
    }
    bank_session_pinned_budget.reset();
    bank_bytes = 0;
  }

  void FreeWaveDeviceRouteBuffers() {
    for (int b = 0; b < 2; ++b) {
      if (d_wave_sorted_routes[b]) {
        cudaFree(d_wave_sorted_routes[b]);
        d_wave_sorted_routes[b] = nullptr;
      }
      if (d_wave_tiles[b]) {
        cudaFree(d_wave_tiles[b]);
        d_wave_tiles[b] = nullptr;
      }
      if (d_wave_num_tiles[b]) {
        cudaFree(d_wave_num_tiles[b]);
        d_wave_num_tiles[b] = nullptr;
      }
      if (d_wave_gu_scales[b]) {
        cudaFree(d_wave_gu_scales[b]);
        d_wave_gu_scales[b] = nullptr;
      }
      if (d_wave_dn_scales[b]) {
        cudaFree(d_wave_dn_scales[b]);
        d_wave_dn_scales[b] = nullptr;
      }
      if (d_wave_var_meta[b]) {
        cudaFree(d_wave_var_meta[b]);
        d_wave_var_meta[b] = nullptr;
      }
    }
    if (d_exp_counts) {
      cudaFree(d_exp_counts);
      d_exp_counts = nullptr;
    }
    device_route_cap = 0;
  }

  void FreePinnedRouteBuffers() {
    bool all_ok = true;
    if (!FreeHostChecked(pinned_topk_idx)) all_ok = false;
    if (!FreeHostChecked(pinned_topk_scales)) all_ok = false;
    if (!FreeHostChecked(pinned_res_sorted_routes)) all_ok = false;
    if (!FreeHostChecked(pinned_res_tiles)) all_ok = false;
    if (!FreeHostChecked(pinned_res_num_tiles)) all_ok = false;
    if (!FreeHostChecked(pinned_exp_counts)) all_ok = false;
    for (int b = 0; b < 2; ++b) {
      if (!FreeHostChecked(pinned_sorted_routes[b])) all_ok = false;
      if (!FreeHostChecked(pinned_tiles[b])) all_ok = false;
      if (!FreeHostChecked(pinned_num_tiles[b])) all_ok = false;
      if (!FreeHostChecked(pinned_wave_gu_scales[b])) all_ok = false;
      if (!FreeHostChecked(pinned_wave_dn_scales[b])) all_ok = false;
      if (!FreeHostChecked(pinned_wave_var_meta[b])) all_ok = false;
    }
    if (route_accounted_pinned_bytes > 0) {
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      if (route_session_pinned_budget) route_session_pinned_budget->BeginFree(route_accounted_pinned_bytes);
      if (host_ledger) host_ledger->BeginFreeAllocated(route_accounted_pinned_bytes);
      if (host_ledger) host_ledger->FinishFreeAllocated(route_accounted_pinned_bytes, all_ok);
      if (route_session_pinned_budget) route_session_pinned_budget->FinishFree(route_accounted_pinned_bytes, all_ok);
      route_accounted_pinned_bytes = 0;
    }
    route_session_pinned_budget.reset();
    pinned_route_cap = 0;
  }

  void FreeRouteBuffers() {
    FreePinnedRouteBuffers();
    FreeWaveDeviceRouteBuffers();
  }

  // Waits until the previous user, possibly on another stream, no longer reads the shared pinned buffers.
  Status WaitForPreviousUse() {
    if (last_use_pending) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(last_use_done)));
      last_use_pending = false;
    }
    return Status::OK();
  }

  Status WaitForBanks() {
    for (int b = 0; b < 2; ++b) {
      if (bank_in_flight[b]) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(h2d_done[b])));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(compute_done[b])));
        bank_in_flight[b] = false;
      }
    }
    return Status::OK();
  }

  Status RecordUse(cudaStream_t stream) {
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(last_use_done, stream)));
    last_use_pending = true;
    return Status::OK();
  }

  void DrainStreamsOnError(cudaStream_t compute_stream) noexcept {
    if (copy_stream) {
      static_cast<void>(cudaStreamSynchronize(copy_stream));
    }
    if (compute_stream) {
      static_cast<void>(cudaStreamSynchronize(compute_stream));
    }
    bank_in_flight[0] = false;
    bank_in_flight[1] = false;
    last_use_pending = false;
  }

  // Requires the owning device to be current.
  void ReleaseAll() {
    std::lock_guard<std::mutex> lk(mu);
    static_cast<void>(WaitForPreviousUse());
    static_cast<void>(WaitForBanks());
    FreeBanks();
    FreeRouteBuffers();
    for (int b = 0; b < 2; ++b) {
      if (h2d_done[b]) {
        cudaEventDestroy(h2d_done[b]);
        h2d_done[b] = nullptr;
      }
      if (compute_done[b]) {
        cudaEventDestroy(compute_done[b]);
        compute_done[b] = nullptr;
      }
      bank_in_flight[b] = false;
    }
    if (last_use_done) {
      cudaEventDestroy(last_use_done);
      last_use_done = nullptr;
    }
    if (exp_counts_ready) {
      cudaEventDestroy(exp_counts_ready);
      exp_counts_ready = nullptr;
    }
    last_use_pending = false;
    if (copy_stream) {
      cudaStreamDestroy(copy_stream);
      copy_stream = nullptr;
    }
  }

  Status EnsureStreamAndEvents() {
    if (!copy_stream) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking)));
    }
    for (int b = 0; b < 2; ++b) {
      if (!h2d_done[b]) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&h2d_done[b], cudaEventDisableTiming)));
      }
      if (!compute_done[b]) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&compute_done[b], cudaEventDisableTiming)));
      }
    }
    if (!last_use_done) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&last_use_done, cudaEventDisableTiming)));
    }
    if (!exp_counts_ready) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&exp_counts_ready, cudaEventDisableTiming)));
    }
    return Status::OK();
  }

  Status EnsureRouteCapacity(
      size_t max_routes,
      bool needs_streaming = true,
      std::shared_ptr<CudaDeviceMemoryBudget> sess_pinned = nullptr) {
    ORT_RETURN_IF_ERROR(EnsureStreamAndEvents());
    const bool need_pinned =
        (max_routes == 0 && pinned_route_cap > 0) ||
        (max_routes > pinned_route_cap) ||
        (max_routes > 0 && route_session_pinned_budget != sess_pinned);
    const bool need_device =
        needs_streaming ? (max_routes > device_route_cap) : (device_route_cap > 0);
    if (!need_pinned && !need_device) {
      return Status::OK();
    }
    ORT_RETURN_IF_ERROR(WaitForPreviousUse());
    ORT_RETURN_IF_ERROR(WaitForBanks());
    const size_t tile_bytes = MaxTilesForRoutes(max_routes) * sizeof(MoEPackedTile);
    if (need_pinned) {
      FreePinnedRouteBuffers();
      if (max_routes > 0) {
        const size_t route_pinned_bytes = RoutePinnedBytes(max_routes);
        auto host_ledger = GetCudaHostPinnedMemoryBudget();
        CudaDeviceMemoryBudget::Reservation sess_res;
        CudaDeviceMemoryBudget::Reservation host_res;
        try {
          if (sess_pinned) sess_res = sess_pinned->Reserve(route_pinned_bytes);
          if (host_ledger) host_res = host_ledger->ReserveAllocated(route_pinned_bytes);
        } catch (const std::exception& ex) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                 "MoEPacked prefill route pinned budget reservation failed (",
                                 route_pinned_bytes, " bytes) against session.moe.offload.pinned_bytes: ", ex.what());
        }
        auto cleanup_partial = gsl::finally([this]() {
          if (pinned_route_cap == 0) {
            FreePinnedRouteBuffers();
          }
        });
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_topk_idx), max_routes * sizeof(int32_t), cudaHostAllocDefault)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_topk_scales), max_routes * sizeof(float), cudaHostAllocDefault)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_res_sorted_routes), max_routes * sizeof(int32_t), cudaHostAllocDefault)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_res_tiles), tile_bytes, cudaHostAllocDefault)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_res_num_tiles), sizeof(int32_t), cudaHostAllocDefault)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_exp_counts), static_cast<size_t>(kMaxExperts) * sizeof(int32_t), cudaHostAllocDefault)));
        for (int b = 0; b < 2; ++b) {
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_sorted_routes[b]), max_routes * sizeof(int32_t), cudaHostAllocDefault)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_tiles[b]), tile_bytes, cudaHostAllocDefault)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_num_tiles[b]), sizeof(int32_t), cudaHostAllocDefault)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_wave_gu_scales[b]), static_cast<size_t>(kWaveExperts) * sizeof(float), cudaHostAllocDefault)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_wave_dn_scales[b]), static_cast<size_t>(kWaveExperts) * sizeof(float), cudaHostAllocDefault)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_wave_var_meta[b]), sizeof(WaveVarMeta), cudaHostAllocDefault)));
        }
        if (sess_res.Active()) sess_res.Commit();
        if (host_res.Active()) host_res.Commit();
        route_accounted_pinned_bytes = route_pinned_bytes;
        route_session_pinned_budget = std::move(sess_pinned);
        pinned_route_cap = max_routes;
      }
    }
    if (need_device) {
      FreeWaveDeviceRouteBuffers();
      if (needs_streaming && max_routes > 0) {
        auto cleanup_dev = gsl::finally([this]() {
          if (device_route_cap == 0) {
            FreeWaveDeviceRouteBuffers();
          }
        });
        for (int b = 0; b < 2; ++b) {
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_wave_sorted_routes[b]), max_routes * sizeof(int32_t))));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_wave_tiles[b]), tile_bytes)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_wave_num_tiles[b]), sizeof(int32_t))));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_wave_gu_scales[b]), static_cast<size_t>(kWaveExperts) * sizeof(float))));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_wave_dn_scales[b]), static_cast<size_t>(kWaveExperts) * sizeof(float))));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_wave_var_meta[b]), sizeof(WaveVarMeta))));
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_exp_counts), static_cast<size_t>(kMaxExperts) * sizeof(int32_t))));
        device_route_cap = max_routes;
      }
    }
    return Status::OK();
  }

  Status EnsureBankCapacity(
      size_t required_bank_bytes,
      std::shared_ptr<CudaDeviceMemoryBudget> sess_pinned = nullptr) {
    if (required_bank_bytes == 0) {
      if (bank_bytes > 0) {
        ORT_RETURN_IF_ERROR(WaitForBanks());
        FreeBanks();
      }
      return Status::OK();
    }
    if (required_bank_bytes <= bank_bytes && bank_session_pinned_budget == sess_pinned) {
      return Status::OK();
    }
    ORT_RETURN_IF_ERROR(WaitForBanks());
    FreeBanks();
    const size_t total_pinned = 2 * required_bank_bytes;
    auto host_ledger = GetCudaHostPinnedMemoryBudget();
    CudaDeviceMemoryBudget::Reservation sess_res;
    CudaDeviceMemoryBudget::Reservation host_res;
    try {
      if (sess_pinned) sess_res = sess_pinned->Reserve(total_pinned);
      if (host_ledger) host_res = host_ledger->ReserveAllocated(total_pinned);
    } catch (const std::exception& ex) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked prefill bank pinned budget reservation failed (",
                             total_pinned, " bytes) against session.moe.offload.pinned_bytes: ", ex.what());
    }
    auto cleanup_partial = gsl::finally([this]() {
      if (bank_bytes == 0) {
        FreeBanks();
      }
    });
    for (int b = 0; b < 2; ++b) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_bank[b]), required_bank_bytes, cudaHostAllocDefault)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&gpu_bank[b]), required_bank_bytes)));
    }
    if (sess_res.Active()) sess_res.Commit();
    if (host_res.Active()) host_res.Commit();
    bank_accounted_pinned_bytes = total_pinned;
    bank_session_pinned_budget = std::move(sess_pinned);
    bank_bytes = required_bank_bytes;
    return Status::OK();
  }

  static MoEPackedSharedPrefillWaveStaging& ForDevice(int device_id) {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    auto& entry = Registry()[device_id];
    if (!entry) {
      entry = std::make_unique<MoEPackedSharedPrefillWaveStaging>();
      entry->device_id = device_id;
    }
    return *entry;
  }

  // Frees every device's staging under its owning device. Entries stay registered so references remain valid.
  static void ReleaseAllDevices() {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    int previous_device = -1;
    const bool has_previous = cudaGetDevice(&previous_device) == cudaSuccess;
    for (auto& [device, entry] : Registry()) {
      if (!entry || cudaSetDevice(device) != cudaSuccess) continue;
      entry->ReleaseAll();
    }
    if (has_previous) {
      static_cast<void>(cudaSetDevice(previous_device));
    }
  }

 private:
  static std::mutex& RegistryMutex() {
    static std::mutex m;
    return m;
  }

  static std::map<int, std::unique_ptr<MoEPackedSharedPrefillWaveStaging>>& Registry() {
    static std::map<int, std::unique_ptr<MoEPackedSharedPrefillWaveStaging>> registry;
    return registry;
  }
};

// One cold expert of a decode step's layer and the rows of the verify window routed to it.
struct MoEPackedColdGroup {
  int expert;
  int count;
  int token_rows[kMoEPackedMaxDecodeRows];
  float scales[kMoEPackedMaxDecodeRows];
};

// Decode CPU-expert call latency by cold routes (1..7, 8 = eight or more), for ORT_QMOE_SHARED_CPU_TIMING. All
// layers share it; the first layer to be destroyed prints it.
struct MoEPackedCpuCallHistogram {
  static constexpr int kBuckets = 9;
  static constexpr int kBins = 101;  // 10 us bins, the last one open-ended
  std::atomic<uint64_t> bins[kBuckets][kBins]{};
  std::atomic<uint64_t> prep_us[kBuckets]{};
  std::atomic<uint64_t> fc1_us[kBuckets]{};
  std::atomic<uint64_t> total_us[kBuckets]{};
  std::atomic<bool> printed{false};

  static MoEPackedCpuCallHistogram& Instance() {
    static MoEPackedCpuCallHistogram* h = new MoEPackedCpuCallHistogram();
    return *h;
  }
  static bool Enabled() {
    static const bool on = [] {
      const std::string v = GetEnvironmentVar("ORT_QMOE_SHARED_CPU_TIMING");
      return !v.empty() && v != "0";
    }();
    return on;
  }
  // ORT_QMOE_SHARED_CPU_HIST_SKIP=N leaves each layer's first N decode calls out of the histogram.
  static uint64_t SkipCalls() {
    static const uint64_t skip = [] {
      int v = 0;
      const std::string s = GetEnvironmentVar("ORT_QMOE_SHARED_CPU_HIST_SKIP");
      if (!s.empty()) static_cast<void>(TryParseStringWithClassicLocale(s, v));
      return static_cast<uint64_t>(std::max(v, 0));
    }();
    return skip;
  }
  void Record(int routes, int64_t prep, int64_t fc1_end, int64_t total) {
    const int b = std::clamp(routes, 0, kBuckets - 1);
    bins[b][std::clamp<int64_t>(total / 10, 0, kBins - 1)].fetch_add(1, std::memory_order_relaxed);
    prep_us[b].fetch_add(static_cast<uint64_t>(std::max<int64_t>(prep, 0)), std::memory_order_relaxed);
    fc1_us[b].fetch_add(static_cast<uint64_t>(std::max<int64_t>(fc1_end, 0)), std::memory_order_relaxed);
    total_us[b].fetch_add(static_cast<uint64_t>(std::max<int64_t>(total, 0)), std::memory_order_relaxed);
  }
  void PrintOnce() {
    if (printed.exchange(true)) return;
    for (int b = 1; b < kBuckets; ++b) {
      uint64_t n = 0;
      for (int i = 0; i < kBins; ++i) n += bins[b][i].load();
      if (n == 0) continue;
      auto pct = [&](double q) {
        uint64_t seen = 0;
        for (int i = 0; i < kBins; ++i) {
          seen += bins[b][i].load();
          if (static_cast<double>(seen) >= q * static_cast<double>(n)) return i * 10 + 5;
        }
        return kBins * 10;
      };
      std::fprintf(stderr,
                   "QMoEOffload cpu_calls routes=%d%s calls=%llu mean_us=%.1f p50_us=%d p90_us=%d prep_us=%.1f "
                   "fc1_end_us=%.1f\n",
                   b, b == kBuckets - 1 ? "+" : "", static_cast<unsigned long long>(n),
                   static_cast<double>(total_us[b].load()) / static_cast<double>(n), pct(0.5), pct(0.9),
                   static_cast<double>(prep_us[b].load()) / static_cast<double>(n),
                   static_cast<double>(fc1_us[b].load()) / static_cast<double>(n));
    }
  }
};

#if defined(_WIN32)
inline int MoEPackedPrefillMemPriority() noexcept {
  static const int prio = []() noexcept -> int {
    int v = 1;
    const std::string raw = GetEnvironmentVar("ORT_QMOE_WIN_PREFILL_MEMPRIO");
    if (!raw.empty()) {
      static_cast<void>(TryParseStringWithClassicLocale(raw, v));
    }
    return (v >= 1 && v <= 5) ? v : 0;
  }();
  return prio;
}

class ScopedMoEPackedPrefillMemPriority final {
 public:
  ScopedMoEPackedPrefillMemPriority() noexcept {
    const int prio = MoEPackedPrefillMemPriority();
    if (prio == 0) return;
    if (GetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &orig_, sizeof(orig_)) == FALSE) return;
    MEMORY_PRIORITY_INFORMATION low{};
    low.MemoryPriority = static_cast<ULONG>(prio);
    active_ = SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &low, sizeof(low)) != FALSE;
  }
  ~ScopedMoEPackedPrefillMemPriority() {
    if (active_) {
      static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &orig_, sizeof(orig_)));
    }
  }
  ScopedMoEPackedPrefillMemPriority(const ScopedMoEPackedPrefillMemPriority&) = delete;
  ScopedMoEPackedPrefillMemPriority& operator=(const ScopedMoEPackedPrefillMemPriority&) = delete;

 private:
  MEMORY_PRIORITY_INFORMATION orig_{};
  bool active_{false};
};
#endif

// Shared parallel prefill worker & staging engine for a secondary Peer GPU (`peer_device_id`).
struct MoEPackedSharedPeerPrefillEngine {
  std::mutex api_mu;
  int primary_device_id{-1};
  int peer_device_id{-1};
  cudaStream_t peer_stream{nullptr};
  cudaEvent_t done_event{nullptr};
  cudaEvent_t primary_consumed_event{nullptr};
  bool primary_consumed_recorded{false};

  size_t chunk_byte_cap{0};
  size_t route_cap{0};
  size_t ws_byte_cap{0};
  uint8_t* d_peer_in{nullptr};
  uint8_t* d_peer_out{nullptr};
  uint8_t* d_peer_ws{nullptr};

  uint8_t* h_chunk_in{nullptr};
  uint8_t* h_chunk_out{nullptr};
  void* d_chunk_out_on_primary{nullptr};
  float* h_peer_scales{nullptr};
  int32_t* h_res_sorted_routes{nullptr};
  MoEPackedTile* h_res_tiles{nullptr};
  int32_t* h_res_num_tiles{nullptr};

  std::mutex job_mu;
  std::condition_variable job_cv;
  std::condition_variable done_cv;
  std::function<Status()> pending_job;
  Status last_status{Status::OK()};
  bool job_busy{false};
  bool stop_worker{false};
  std::thread worker_thread;

  static constexpr int kStageHelperThreads = 3;
  std::mutex stage_mu;
  std::condition_variable stage_cv;
  std::condition_variable stage_done_cv;
  std::function<void(int)> stage_fn;
  int stage_total_tasks{0};
  std::atomic<int> stage_next_task{0};
  int stage_active_workers{0};
  uint64_t stage_epoch{0};
  bool stop_stage{false};
  std::vector<std::thread> stage_threads;

  ~MoEPackedSharedPeerPrefillEngine() {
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
            st = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked peer prefill worker exception: ", ex.what());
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
            std::function<void(int)> fn;
            int total = 0;
            {
              std::unique_lock<std::mutex> lk(stage_mu);
              stage_cv.wait(lk, [&]() { return stop_stage || stage_epoch != seen_epoch; });
              if (stop_stage) return;
              seen_epoch = stage_epoch;
              fn = stage_fn;
              total = stage_total_tasks;
            }
            for (;;) {
              const int idx = stage_next_task.fetch_add(1, std::memory_order_relaxed);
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
  void ParallelStage(int num_tasks, Fn&& fn) {
    if (num_tasks <= 0) return;
    if (num_tasks == 1 || stage_threads.empty()) {
      for (int i = 0; i < num_tasks; ++i) fn(i);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(stage_mu);
      stage_fn = [&](int idx) { fn(idx); };
      stage_total_tasks = num_tasks;
      stage_next_task.store(0, std::memory_order_relaxed);
      stage_active_workers = static_cast<int>(stage_threads.size());
      ++stage_epoch;
    }
    stage_cv.notify_all();
    for (;;) {
      const int idx = stage_next_task.fetch_add(1, std::memory_order_relaxed);
      if (idx >= num_tasks) break;
      fn(idx);
    }
    {
      std::unique_lock<std::mutex> lk(stage_mu);
      stage_done_cv.wait(lk, [&]() { return stage_active_workers == 0; });
      stage_fn = nullptr;
    }
  }

  Status EnsureCapacity(int prim_dev, int p_dev, size_t req_chunk_bytes, size_t req_routes, size_t req_ws_bytes) {
    EnsureWorkersStarted();
    primary_device_id = prim_dev;
    peer_device_id = p_dev;

    int prev_dev = -1;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    auto restore = gsl::finally([prev_dev, has_prev]() {
      if (has_prev) static_cast<void>(cudaSetDevice(prev_dev));
    });

    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(prim_dev)));
    if (!primary_consumed_event) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&primary_consumed_event, cudaEventDisableTiming)));
    }

    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(p_dev)));
    if (!peer_stream) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking)));
    }
    if (!done_event) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming)));
    }

    if (req_chunk_bytes > chunk_byte_cap) {
      if (peer_stream) ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamSynchronize(peer_stream)));
      if (primary_consumed_recorded && primary_consumed_event) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(prim_dev)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(primary_consumed_event)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(p_dev)));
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
      if (h_chunk_in) {
        static_cast<void>(cudaFreeHost(h_chunk_in));
        h_chunk_in = nullptr;
      }
      if (h_chunk_out) {
        static_cast<void>(cudaFreeHost(h_chunk_out));
        h_chunk_out = nullptr;
        d_chunk_out_on_primary = nullptr;
      }
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_peer_in), req_chunk_bytes)));
      // The output holds an FP32 partial sum, twice the 16-bit activation size.
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_peer_out), req_chunk_bytes * 2)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(
          reinterpret_cast<void**>(&h_chunk_in), req_chunk_bytes, cudaHostAllocPortable)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(
          reinterpret_cast<void**>(&h_chunk_out), req_chunk_bytes * 2, cudaHostAllocMapped | cudaHostAllocPortable)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(prim_dev)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostGetDevicePointer(&d_chunk_out_on_primary, h_chunk_out, 0)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(p_dev)));
      chunk_byte_cap = req_chunk_bytes;
    }

    if (req_ws_bytes > ws_byte_cap) {
      if (peer_stream) ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamSynchronize(peer_stream)));
      if (d_peer_ws) {
        static_cast<void>(cudaFree(d_peer_ws));
        d_peer_ws = nullptr;
      }
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&d_peer_ws), req_ws_bytes)));
      ws_byte_cap = req_ws_bytes;
    }

    if (req_routes > route_cap) {
      if (peer_stream) ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamSynchronize(peer_stream)));
      if (h_peer_scales) {
        static_cast<void>(cudaFreeHost(h_peer_scales));
        h_peer_scales = nullptr;
      }
      if (h_res_sorted_routes) {
        static_cast<void>(cudaFreeHost(h_res_sorted_routes));
        h_res_sorted_routes = nullptr;
      }
      if (h_res_tiles) {
        static_cast<void>(cudaFreeHost(h_res_tiles));
        h_res_tiles = nullptr;
      }
      if (h_res_num_tiles) {
        static_cast<void>(cudaFreeHost(h_res_num_tiles));
        h_res_num_tiles = nullptr;
      }
      const size_t max_tiles = MoEPackedSharedPrefillWaveStaging::MaxTilesForRoutes(req_routes);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(
          reinterpret_cast<void**>(&h_peer_scales), req_routes * sizeof(float), cudaHostAllocPortable)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(
          reinterpret_cast<void**>(&h_res_sorted_routes), req_routes * sizeof(int32_t), cudaHostAllocPortable)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(
          reinterpret_cast<void**>(&h_res_tiles), max_tiles * sizeof(MoEPackedTile), cudaHostAllocPortable)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(
          reinterpret_cast<void**>(&h_res_num_tiles), sizeof(int32_t), cudaHostAllocPortable)));
      route_cap = req_routes;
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
      if (d_peer_ws) {
        static_cast<void>(cudaFree(d_peer_ws));
        d_peer_ws = nullptr;
      }
    }
    if (h_chunk_in) {
      static_cast<void>(cudaFreeHost(h_chunk_in));
      h_chunk_in = nullptr;
    }
    if (h_chunk_out) {
      static_cast<void>(cudaFreeHost(h_chunk_out));
      h_chunk_out = nullptr;
      d_chunk_out_on_primary = nullptr;
    }
    if (h_peer_scales) {
      static_cast<void>(cudaFreeHost(h_peer_scales));
      h_peer_scales = nullptr;
    }
    if (h_res_sorted_routes) {
      static_cast<void>(cudaFreeHost(h_res_sorted_routes));
      h_res_sorted_routes = nullptr;
    }
    if (h_res_tiles) {
      static_cast<void>(cudaFreeHost(h_res_tiles));
      h_res_tiles = nullptr;
    }
    if (h_res_num_tiles) {
      static_cast<void>(cudaFreeHost(h_res_num_tiles));
      h_res_num_tiles = nullptr;
    }
    chunk_byte_cap = 0;
    route_cap = 0;
    ws_byte_cap = 0;
    if (has_prev) static_cast<void>(cudaSetDevice(prev_dev));
  }

  static MoEPackedSharedPeerPrefillEngine& ForDevices(int primary_dev, int peer_dev) {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    auto& entry = Registry()[{primary_dev, peer_dev}];
    if (!entry) {
      entry = std::make_unique<MoEPackedSharedPeerPrefillEngine>();
      entry->primary_device_id = primary_dev;
      entry->peer_device_id = peer_dev;
    }
    return *entry;
  }

  static void ReleaseAll() noexcept {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    for (auto& [key, entry] : Registry()) {
      if (entry) entry->Shutdown();
    }
  }

 private:
  static std::mutex& RegistryMutex() {
    static std::mutex m;
    return m;
  }

  static std::map<std::pair<int, int>, std::unique_ptr<MoEPackedSharedPeerPrefillEngine>>& Registry() {
    static std::map<std::pair<int, int>, std::unique_ptr<MoEPackedSharedPeerPrefillEngine>> reg;
    return reg;
  }
};

struct MoEPackedOffloadState {
  static constexpr int kLentSlot = -2;
  struct HostSlot {
    uint8_t* gate{};
    uint8_t* up{};
    uint8_t* down{};

    explicit operator bool() const noexcept { return gate != nullptr; }
  };
  struct BackingSlot {
    std::shared_ptr<MoEPackedVmmWeights> banks;
    MoEPackedSlotWeights weights{};
    int slot{};
  };

  int device_id{0};
  int32_t layer_index{-1};
  int32_t num_experts{0};
  int32_t hidden_size{0};
  int32_t inter_size{0};
  int32_t k{0};
  bool is_bf16{true};
  bool normalize_routing_weights{true};
  bool situ_activation{false};
  float situ_beta{4.0f};
  float situ_linear_beta{25.0f};
  // relu2: non-gated FC1 (gate projection only); the up bank is empty and ColdUpPtr aliases the gate bank.
  bool relu_squared{false};
  float relu2_softcap{0.0f};
  bool sigmoid_routing{false};
  float routed_scaling_factor{1.0f};
  float routing_epsilon{0.0f};
  int gate_type{0};
  int up_type{0};
  int down_type{0};
  size_t gate_row_bytes{0};
  size_t up_row_bytes{0};
  size_t down_row_bytes{0};
  size_t gate_exp_bytes{0};
  size_t up_exp_bytes{0};
  size_t down_exp_bytes{0};
  size_t host_gate_exp_stride{0};
  size_t host_up_exp_stride{0};
  size_t slot_bytes{0};

  // Per-expert variable-rate CPTC metadata (active when is_var_cptc == true).
  bool is_var_cptc{false};
  std::vector<uint64_t> var_host_gate_off;
  std::vector<uint64_t> var_host_up_off;
  std::vector<uint64_t> var_host_down_off;
  std::vector<uint32_t> var_expert_gate_bytes;
  std::vector<uint32_t> var_expert_up_bytes;
  std::vector<uint32_t> var_expert_down_bytes;
  std::vector<uint8_t> var_expert_gate_type;
  std::vector<uint8_t> var_expert_down_type;
  std::vector<uint8_t> var_expert_gate_bits;
  std::vector<uint8_t> var_expert_down_bits;
  size_t var_max_slot_bytes{0};
  std::vector<size_t> var_slot_gate_off;
  std::vector<size_t> var_slot_up_off;
  std::vector<size_t> var_slot_down_off;
  std::vector<uint32_t> var_slot_gate_cap;
  std::vector<uint32_t> var_slot_up_cap;
  std::vector<uint32_t> var_slot_down_cap;
  std::vector<uint8_t> var_slot_gate_bits;
  std::vector<uint8_t> var_slot_down_bits;
  IAllocatorUniquePtr<const uint8_t*> d_slot_gate_ptrs;
  IAllocatorUniquePtr<const uint8_t*> d_slot_up_ptrs;
  IAllocatorUniquePtr<const uint8_t*> d_slot_down_ptrs;
  IAllocatorUniquePtr<uint8_t> d_slot_gate_bits;
  IAllocatorUniquePtr<uint8_t> d_slot_down_bits;

  const uint8_t* host_gate_w{nullptr};
  const uint8_t* host_up_w{nullptr};
  const uint8_t* host_down_w{nullptr};
  std::vector<float> host_gate_up_scales;
  std::vector<float> host_down_scales;

  mutable std::shared_mutex evict_mu;
  mutable std::mutex state_mu;
  std::shared_ptr<MoEPackedOffloadState> shared_primary;
  std::vector<int32_t> ranked_experts;
  // Indexed by physical slot so reclaim/restore cycles cannot reassign experts based on request history.
  std::vector<int32_t> reclaimed_slot_experts;
  int32_t resident_slots{0};
  int32_t live_resident_slots{0};
  int32_t core_slots{0};
  int32_t max_physical_slots{0};
  int32_t active_physical_slots{0};
  int32_t host_cache_slots{0};
  bool is_adaptive{false};
  bool has_initial_profile{false};
  bool cpu_execution_enabled{true};
  // -1 when the node has no ep.cuda.moe_packed_cpu_q8_dot session config; ORT_MOE_PACKED_CPU_Q8_DOT applies then.
  int cpu_q8_dot_mode{-1};
  int cpu_threads{1};
  // From the node's MoEPackedSessionSettings.
  bool cpu_wide_rows{false};
  bool host_vmm_prefault{false};
  bool exl3_cpu_int8{false};
  int promos_per_step{MoEPackedSessionSettings::kDefaultPromosPerStep};
  int promos_per_layer{MoEPackedSessionSettings::kDefaultPromosPerLayer};
  int promo_pace_gbps{MoEPackedSessionSettings::kDefaultPromoPaceGbps};
  uint64_t decode_ema_steps{0};
  std::atomic<bool> has_decode_misses{false};
  std::shared_ptr<onnxruntime::cuda::QMoESessionController> session_controller;
  std::shared_ptr<onnxruntime::cuda::QMoEInvocationRecord> invocation;
  std::vector<int32_t> host_expert_to_slot;
  std::vector<int32_t> slot_to_expert;
  // Slots below resident_slots belong to this bank. Higher indices may address a different layer's
  // non-elastic bank range. The device table's address is fixed for the life of the captured graphs.
  std::vector<BackingSlot> borrowed_slots;
  std::vector<MoEPackedSlotWeights> borrowed_weights;
  IAllocatorUniquePtr<MoEPackedSlotWeights> d_borrowed_weights;
  std::atomic<bool> residency_publish_failed{false};
  std::mutex decode_scores_mutex;
  float exposed_misses_ema{0.0f};
  bool share_host_spares{false};
  // Doorbell-thread-only history. The predictor never changes routing or residency.
  int temporal_prefetch_count{0};
  bool next_layer_resolved{false};
  MoEPackedOffloadState* next_layer{};
  std::vector<uint8_t> recent_cold;
  std::array<int, 2> warmed_experts{-1, -1};
  uint64_t prefetch_experts{0};
  uint64_t prefetch_complete{0};
  uint64_t prefetch_hits{0};
  uint64_t prefetch_calls{0};
  onnxruntime::moe_offload::MoeExpertSourceDescriptor source_desc;
  std::vector<int32_t> evictable_host_experts;
  std::vector<uint8_t> is_evictable_host_expert;
  std::vector<int32_t> decode_touched_evictable_experts;
  std::vector<float> expert_ema;
  // Position of each expert in the load-time ranking (0 = most routed); breaks EMA ties in TakeColderHostSlot.
  std::vector<int32_t> profile_rank;
  std::vector<float> x_f32_buf;
  std::vector<float> inter_buf;
  std::vector<float> exl3_rot_buf;  // EXL3 cold decode: the routes' rotated gate, up and down inputs
  // INT8 forms of exl3_rot_buf (codes, block scales, block code sums, row sums), quantized once per rotated input.
  std::vector<int8_t> exl3_q_buf;
  std::vector<float> exl3_qscale_buf;
  std::vector<int32_t> exl3_qisum_buf;
  std::vector<gguf_quant::GgufQ8Block> x_q8_buf;
  std::vector<gguf_quant::GgufQ8Block> inter_q8_buf;
  std::unique_ptr<onnxruntime::cuda::CudaVmmMultiBankBuffer> vmm_resident_buf;
  IAllocatorUniquePtr<uint8_t> gpu_resident_buf;
  std::shared_ptr<MoEPackedVmmWeights> vmm_weights;
  uint8_t* gpu_gate_bank{nullptr};
  uint8_t* gpu_up_bank{nullptr};
  uint8_t* gpu_down_bank{nullptr};
  IAllocatorUniquePtr<int32_t> d_expert_to_slot;
  IAllocatorUniquePtr<float> d_res_gate_up_scales;
  IAllocatorUniquePtr<float> d_res_down_scales;
  IAllocatorUniquePtr<uint8_t> d_decode_ws;

  // Parallel Peer GPU (Tier-1..N, up to 7 peer GPUs = 8 GPUs total) state
  struct PeerDeviceState {
    int device_id{-1};
    int32_t resident_slots{0};
    bool bf16_tc_supported{false};
    std::vector<int32_t> slot_to_expert;
    uint8_t* gpu_resident_buf{nullptr};
    uint8_t* gpu_gate_bank{nullptr};
    uint8_t* gpu_up_bank{nullptr};
    uint8_t* gpu_down_bank{nullptr};
    uint8_t* d_decode_ws{nullptr};
    // Per-expert scales indexed by peer-local slot; null when the layer has no scale inputs.
    float* d_gate_up_scales{nullptr};
    float* d_down_scales{nullptr};
    MoEPackedPeerDecodePinned* d_peer_pinned_on_peer{nullptr};
    MoEPackedDecodePinned* d_primary_pinned_on_peer{nullptr};
  };
  std::vector<PeerDeviceState> peer_devices;
  int peer_device_id{-1};                    // First peer GPU ordinal for quick checks/logs (-1 when none)
  int32_t peer_resident_slots{0};            // Total resident slots across all peer GPUs
  std::vector<int32_t> peer_expert_to_slot;  // Packed `(peer_idx << 20) | local_slot` or -1
  IAllocatorUniquePtr<int32_t> d_peer_expert_to_slot;
  MoEPackedPeerDecodePinned* h_peer_decode_pinned{nullptr};
  MoEPackedPeerDecodePinned* d_peer_decode_pinned_primary{nullptr};
  std::atomic<uint64_t> prefill_peer_routes{0};
  std::atomic<uint64_t> peer_decode_launches{0};

  // Deferred Finalize state for `MoeSharedExpertBridge` (`GatedAdd` shared-expert overlap)
  int deferred_num_rows{0};
  int deferred_num_peers{0};
  void* deferred_output{nullptr};

  IAllocatorUniquePtr<uint8_t> d_uva_ptrs_buf;
  const uint8_t* const* d_uva_gate_ptrs{nullptr};
  const uint8_t* const* d_uva_up_ptrs{nullptr};
  const uint8_t* const* d_uva_down_ptrs{nullptr};
  int uva_share_256{0};
  std::vector<uint8_t> is_host_pinned_cold;
  std::vector<std::pair<uintptr_t, uintptr_t>> registered_cold_spans;
  // Slab lifetime covers every registered layer. Pointer triples can move between compatible layers.
  std::vector<HostSlot> host_slots;
  std::vector<HostSlot> free_host_slots;
  std::atomic<uint64_t> demoted_host_slots{0};

  bool HasHostVmm() const noexcept { return !host_slots.empty(); }
  mutable std::atomic<uint64_t> residency_evict_gen{1};
  mutable std::shared_ptr<std::atomic<uint64_t>> mapped_prefetch_completed_gen{
      std::make_shared<std::atomic<uint64_t>>(0)};

  bool IsDirectFileMapped() const noexcept {
    const MoEPackedOffloadState* o = EffectiveOwner();
    return !o->HasHostVmm() && o->host_gate_w != nullptr && o->host_up_w != nullptr && o->host_down_w != nullptr &&
           o->resident_slots < o->num_experts;
  }

  void PostMappedNonResidentPrefetch() const;
  // CPU experts use Q8_0 activations only when opted in; otherwise decode uses FP32 dot products and prefill keeps
  // every expert on the GPU.
  bool CpuQ8DotRequested() const {
    if (cpu_q8_dot_mode >= 0) return cpu_q8_dot_mode > 0;
    static const int env_mode = ParseOptionalQ8Mode(GetEnvironmentVar("ORT_MOE_PACKED_CPU_Q8_DOT"));
    return env_mode > 0;
  }
  HostSlot GetHostSlot(int expert) const noexcept {
    return static_cast<size_t>(expert) < host_slots.size() ? host_slots[expert] : HostSlot{};
  }
  HostSlot TakeHostSlot() noexcept {
    if (free_host_slots.empty()) return {};
    const HostSlot slot = free_host_slots.back();
    free_host_slots.pop_back();
    return slot;
  }
  // When no spare is left, an expert leaving the GPU takes the pinned slot of this layer's coldest host expert (lowest
  // EMA, then least routed in the load-time ranking), provided that expert is colder than `victim`. Otherwise the
  // victim, often routed again soon, would run from file-backed pages that the OS may page out under memory pressure
  // and read back from disk. The demoted expert falls back to its file-backed weights, which hold the same bytes.
  // `skip(e)` excludes experts whose slot may still be read. The caller ensures nothing else reads host_slots
  // concurrently.
  template <typename Skip>
  HostSlot TakeColderHostSlot(int victim, const Skip& skip) {
    if (victim < 0 || victim >= num_experts || host_slots.empty()) return {};
    int coldest = -1;
    {
      const std::lock_guard score_lock(decode_scores_mutex);
      float coldest_ema = expert_ema[static_cast<size_t>(victim)];
      for (int e = 0; e < num_experts; ++e) {
        const size_t i = static_cast<size_t>(e);
        if (!host_slots[i] || host_expert_to_slot[i] >= 0) continue;
        const float ema = expert_ema[i];
        const bool colder = ema < coldest_ema ||
                            (coldest >= 0 && ema == coldest_ema &&
                             profile_rank[i] > profile_rank[static_cast<size_t>(coldest)]);
        if (colder && !skip(e)) {
          coldest = e;
          coldest_ema = ema;
        }
      }
    }
    if (coldest < 0) return {};
    demoted_host_slots.fetch_add(1, std::memory_order_relaxed);
    return std::exchange(host_slots[static_cast<size_t>(coldest)], {});
  }

  size_t ExpertGateBytes(int exp) const noexcept {
    return is_var_cptc ? static_cast<size_t>(var_expert_gate_bytes[static_cast<size_t>(exp)]) : gate_exp_bytes;
  }
  size_t ExpertUpBytes(int exp) const noexcept {
    return is_var_cptc ? static_cast<size_t>(var_expert_up_bytes[static_cast<size_t>(exp)]) : up_exp_bytes;
  }
  size_t ExpertDownBytes(int exp) const noexcept {
    return is_var_cptc ? static_cast<size_t>(var_expert_down_bytes[static_cast<size_t>(exp)]) : down_exp_bytes;
  }
  size_t ExpertTotalBytes(int exp) const noexcept {
    return ExpertGateBytes(exp) + ExpertUpBytes(exp) + ExpertDownBytes(exp);
  }
  size_t MaxSlotBytes() const noexcept { return is_var_cptc ? var_max_slot_bytes : slot_bytes; }
  int ExpertGateType(int exp) const noexcept {
    return is_var_cptc ? static_cast<int>(var_expert_gate_type[static_cast<size_t>(exp)]) : gate_type;
  }
  int ExpertUpType(int exp) const noexcept {
    return is_var_cptc ? static_cast<int>(var_expert_gate_type[static_cast<size_t>(exp)]) : up_type;
  }
  int ExpertDownType(int exp) const noexcept {
    return is_var_cptc ? static_cast<int>(var_expert_down_type[static_cast<size_t>(exp)]) : down_type;
  }
  bool SlotFitsExpert(int slot, int exp) const noexcept {
    if (!is_var_cptc) return true;
    const size_t s = static_cast<size_t>(slot);
    const size_t e = static_cast<size_t>(exp);
    return s < var_slot_gate_cap.size() && e < var_expert_gate_bytes.size() &&
           var_slot_gate_cap[s] >= var_expert_gate_bytes[e] &&
           var_slot_up_cap[s] >= var_expert_up_bytes[e] &&
           var_slot_down_cap[s] >= var_expert_down_bytes[e];
  }

  BackingSlot BackingFor(int slot) noexcept {
    return slot < resident_slots ? BackingSlot{vmm_weights, NativeWeights(slot), slot}
                                 : borrowed_slots[slot - resident_slots];
  }
  MoEPackedSlotWeights NativeWeights(int slot) const noexcept {
    const size_t s = static_cast<size_t>(slot);
    if (is_var_cptc) {
      // relu2 experts have no up bytes; alias the gate slab so up pointers stay inside the expert's weights.
      const uint8_t* gate = gpu_gate_bank + var_slot_gate_off[s];
      return {gate, relu_squared ? gate : gpu_up_bank + var_slot_up_off[s], gpu_down_bank + var_slot_down_off[s]};
    }
    return {gpu_gate_bank + s * gate_exp_bytes, gpu_up_bank + s * up_exp_bytes, gpu_down_bank + s * down_exp_bytes};
  }
  void SetBorrowedSlot(int slot, BackingSlot backing) noexcept {
    borrowed_weights[slot - resident_slots] = backing.weights;
    borrowed_slots[slot - resident_slots] = std::move(backing);
  }
  bool CanShareSlotsWith(const MoEPackedOffloadState& other) const noexcept {
    return !is_var_cptc && !other.is_var_cptc &&
           d_borrowed_weights && other.d_borrowed_weights && session_controller == other.session_controller &&
           device_id == other.device_id && hidden_size == other.hidden_size && inter_size == other.inter_size &&
           gate_type == other.gate_type && up_type == other.up_type && down_type == other.down_type &&
           gate_exp_bytes == other.gate_exp_bytes && up_exp_bytes == other.up_exp_bytes &&
           down_exp_bytes == other.down_exp_bytes;
  }
  const MoEPackedOffloadState* EffectiveOwner() const noexcept {
    return shared_primary ? shared_primary.get() : this;
  }
  MoEPackedOffloadState* EffectiveOwner() noexcept {
    return shared_primary ? shared_primary.get() : this;
  }
  void SetResidentParams(MoEPackedParams& p) const noexcept {
    const MoEPackedOffloadState* o = EffectiveOwner();
    p.native_slots = o->resident_slots;
    p.borrowed_weights = o->d_borrowed_weights.get();
    if (o->is_var_cptc) {
      p.var_gate_ptrs = o->d_slot_gate_ptrs.get();
      p.var_up_ptrs = o->d_slot_up_ptrs.get();
      p.var_down_ptrs = o->d_slot_down_ptrs.get();
      p.var_gate_bits = o->d_slot_gate_bits.get();
      p.var_down_bits = o->d_slot_down_bits.get();
    }
  }

  const uint8_t* ColdGatePtr(int exp) const noexcept {
    const MoEPackedOffloadState* o = EffectiveOwner();
    if (const auto slot = o->GetHostSlot(exp)) return slot.gate;
    if (o->is_var_cptc) return o->host_gate_w + o->var_host_gate_off[static_cast<size_t>(exp)];
    return o->host_gate_w + static_cast<size_t>(exp) * o->host_gate_exp_stride;
  }
  const uint8_t* ColdUpPtr(int exp) const noexcept {
    const MoEPackedOffloadState* o = EffectiveOwner();
    if (const auto slot = o->GetHostSlot(exp)) return slot.up;
    if (o->is_var_cptc) return o->host_up_w + o->var_host_up_off[static_cast<size_t>(exp)];
    return o->host_up_w + static_cast<size_t>(exp) * o->host_up_exp_stride;
  }
  const uint8_t* ColdDownPtr(int exp) const noexcept {
    const MoEPackedOffloadState* o = EffectiveOwner();
    if (const auto slot = o->GetHostSlot(exp)) return slot.down;
    if (o->is_var_cptc) return o->host_down_w + o->var_host_down_off[static_cast<size_t>(exp)];
    return o->host_down_w + static_cast<size_t>(exp) * o->down_exp_bytes;
  }
  bool IsColdPinned(int exp) const noexcept {
    const MoEPackedOffloadState* o = EffectiveOwner();
    if (o->GetHostSlot(exp)) return true;
    return exp >= 0 && static_cast<size_t>(exp) < o->is_host_pinned_cold.size() &&
           o->is_host_pinned_cold[static_cast<size_t>(exp)] != 0;
  }
  // Queues a cold expert that has no pinned host copy for MappedExpertWarmer.
  void WarmIfMapped(int exp) const {
    if (exp >= 0 && exp < num_experts && host_vmm_prefault && !IsColdPinned(exp)) {
      MappedExpertWarmer::Instance().Warm(ColdGatePtr(exp), ExpertGateBytes(exp), ColdUpPtr(exp), ExpertUpBytes(exp),
                                          ColdDownPtr(exp), ExpertDownBytes(exp));
    }
  }
  bool mapped_experts_warmed{false};
  int32_t ActiveOccupiedSlots() const noexcept {
    const MoEPackedOffloadState* owner = EffectiveOwner();
    std::lock_guard<std::mutex> lk(owner->state_mu);
    int32_t occ = 0;
    const int32_t bound = std::min<int32_t>(owner->active_physical_slots, static_cast<int32_t>(owner->slot_to_expert.size()));
    for (int32_t s = 0; s < bound; ++s) {
      if (owner->slot_to_expert[static_cast<size_t>(s)] >= 0) ++occ;
    }
    return occ;
  }
  bool HasElasticSlab() const noexcept { return !shared_primary && vmm_resident_buf != nullptr; }
  Status TryEvictElasticBytes(size_t min_bytes_to_free, size_t& out_freed) noexcept;
  Status TryRestoreElasticBytes(size_t& out_restored) noexcept;
  size_t EvictElasticBytes(size_t min_bytes_to_free) noexcept;
  size_t RestoreElasticBytes() noexcept;
  size_t CurrentElasticEvictedBytes() const noexcept;

  MoEPackedDecodePinned* h_decode_pinned{nullptr};
  MoEPackedDecodePinned* d_decode_pinned{nullptr};
  int32_t last_seen_seq{0};
  size_t decode_pinned_accounted_bytes{0};
  std::shared_ptr<CudaDeviceMemoryBudget> decode_session_pinned_budget;

  float tail_sub_threshold{0.0f};
  int32_t tail_sub_min_rank{6};
  float min_expert_weight{0.0f};
  bool skip_tail_cold_only{true};

  // Telemetry counters for ORT_QMOE_SHARED_CPU_TIMING / ORT_QMOE_SHARED_RESIDENT_LOG
  std::atomic<uint64_t> decode_calls{0};
  std::atomic<uint64_t> decode_routes{0};
  std::atomic<uint64_t> decode_cold_routes{0};
  std::atomic<uint64_t> decode_cold_experts{0};
  uint64_t decode_mapped_experts{0};
  std::atomic<uint64_t> decode_cpu_us{0};
  std::atomic<uint64_t> decode_prep_us{0};
  std::atomic<uint64_t> decode_fc1_us{0};
  std::atomic<uint64_t> decode_fc2_us{0};
  std::atomic<uint64_t> decode_fused_calls{0};
  std::atomic<uint64_t> decode_verify_calls{0};
  std::atomic<uint64_t> decode_verify_mismatches{0};
  std::atomic<uint64_t> prefill_routes{0};
  std::atomic<uint64_t> prefill_hit_routes{0};
  std::atomic<uint64_t> total_promotions{0};
  std::atomic<uint64_t> stream_tiles{0};
  std::atomic<uint64_t> stream_experts{0};
  std::atomic<uint64_t> stream_routes{0};
  std::atomic<uint64_t> stream_waves{0};
  // Prefill wave experts without a pinned host copy, which the CPU copies into the staging bank.
  std::atomic<uint64_t> stream_staged_experts{0};
  std::atomic<bool> prefill_touched_evictable{false};

  bool InWarmup() const noexcept {
    return session_controller != nullptr && session_controller->RunControls().InWarmup();
  }

  void RegisterInvocation(cudaStream_t stream) {
    if (session_controller) {
      invocation->main_stream = stream;
      invocation->has_main_stream = true;
      session_controller->RegisterInvocation(invocation);
    }
  }

  void FreeDecodePinned() noexcept {
    bool ok = true;
    if (h_decode_pinned) {
      ok = (cudaFreeHost(h_decode_pinned) == cudaSuccess);
      h_decode_pinned = nullptr;
      d_decode_pinned = nullptr;
      for (auto& pd : peer_devices) pd.d_primary_pinned_on_peer = nullptr;
    }
    if (decode_pinned_accounted_bytes > 0) {
      auto host_ledger = GetCudaHostPinnedMemoryBudget();
      if (decode_session_pinned_budget) decode_session_pinned_budget->BeginFree(decode_pinned_accounted_bytes);
      if (host_ledger) host_ledger->BeginFreeAllocated(decode_pinned_accounted_bytes);
      if (host_ledger) host_ledger->FinishFreeAllocated(decode_pinned_accounted_bytes, ok);
      if (decode_session_pinned_budget) decode_session_pinned_budget->FinishFree(decode_pinned_accounted_bytes, ok);
      decode_pinned_accounted_bytes = 0;
    }
    decode_session_pinned_budget.reset();
  }

  Status TryAllocateDecodePinned(uint64_t policy_pinned_limit) {
    if (h_decode_pinned != nullptr) return Status::OK();
    constexpr size_t kDecodePinnedBytes = sizeof(MoEPackedDecodePinned);
    if (kDecodePinnedBytes > policy_pinned_limit) {
      return Status::OK();
    }
    auto sess_pinned = session_controller ? session_controller->PinnedBudget() : nullptr;
    auto host_ledger = GetCudaHostPinnedMemoryBudget();
    CudaDeviceMemoryBudget::Reservation sess_res;
    CudaDeviceMemoryBudget::Reservation host_res;
    try {
      if (sess_pinned) sess_res = sess_pinned->Reserve(kDecodePinnedBytes);
      if (host_ledger) host_res = host_ledger->ReserveAllocated(kDecodePinnedBytes);
    } catch (const std::exception&) {
      return Status::OK();
    }
    if (session_controller) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(session_controller->DeviceId())));
    }
    MoEPackedDecodePinned* h_ptr = nullptr;
    cudaError_t err = cudaHostAlloc(
        reinterpret_cast<void**>(&h_ptr), kDecodePinnedBytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
      return CUDA_CALL(err);
    }
    new (h_ptr) MoEPackedDecodePinned{};
    MoEPackedDecodePinned* d_ptr = nullptr;
    err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ptr), h_ptr, 0);
    if (err != cudaSuccess) {
      static_cast<void>(cudaFreeHost(h_ptr));
      return CUDA_CALL(err);
    }
    if (sess_res.Active()) sess_res.Commit();
    if (host_res.Active()) host_res.Commit();
    h_decode_pinned = h_ptr;
    d_decode_pinned = d_ptr;
    last_seen_seq = 0;
    decode_pinned_accounted_bytes = kDecodePinnedBytes;
    decode_session_pinned_budget = std::move(sess_pinned);
    return EnsurePeerDecodePinnedMapped();
  }

  bool HasPeerDecodeActive() const noexcept {
    if (peer_devices.empty() || peer_resident_slots <= 0) return false;
    for (const auto& pd : peer_devices) {
      if (pd.d_decode_ws == nullptr || pd.gpu_resident_buf == nullptr) return false;
    }
    return true;
  }

  Status EnsurePeerDecodePinnedMapped() {
    if (!HasPeerDecodeActive() || h_decode_pinned == nullptr) {
      return Status::OK();
    }
    int prev_dev = -1;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    auto restore = gsl::finally([prev_dev, has_prev]() {
      if (has_prev) static_cast<void>(cudaSetDevice(prev_dev));
    });

    const size_t n_peers = peer_devices.size();
    if (h_peer_decode_pinned == nullptr) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(device_id)));
      MoEPackedPeerDecodePinned* hp = nullptr;
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(
          reinterpret_cast<void**>(&hp), sizeof(MoEPackedPeerDecodePinned) * n_peers,
          cudaHostAllocMapped | cudaHostAllocPortable)));
      for (size_t p = 0; p < n_peers; ++p) {
        new (hp + p) MoEPackedPeerDecodePinned{};
      }
      MoEPackedPeerDecodePinned* dp_prim = nullptr;
      cudaError_t e0 = cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp_prim), hp, 0);
      if (e0 != cudaSuccess) {
        static_cast<void>(cudaFreeHost(hp));
        return CUDA_CALL(e0);
      }
      for (size_t p = 0; p < n_peers; ++p) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(peer_devices[p].device_id)));
        MoEPackedPeerDecodePinned* dp_peer_base = nullptr;
        cudaError_t e1 = cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp_peer_base), hp, 0);
        if (e1 != cudaSuccess) {
          static_cast<void>(cudaFreeHost(hp));
          return CUDA_CALL(e1);
        }
        peer_devices[p].d_peer_pinned_on_peer = dp_peer_base + p;
      }
      h_peer_decode_pinned = hp;
      d_peer_decode_pinned_primary = dp_prim;
    }
    for (size_t p = 0; p < n_peers; ++p) {
      if (peer_devices[p].d_primary_pinned_on_peer == nullptr && h_decode_pinned != nullptr) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(peer_devices[p].device_id)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&peer_devices[p].d_primary_pinned_on_peer), h_decode_pinned, 0)));
      }
    }
    return Status::OK();
  }

  bool IsPeerResident(int exp) const noexcept {
    return exp >= 0 && static_cast<size_t>(exp) < peer_expert_to_slot.size() &&
           peer_expert_to_slot[static_cast<size_t>(exp)] >= 0;
  }

  ~MoEPackedOffloadState();
  void RunColdDecodeStep();
#if ORT_MOE_PACKED_CPU_X86_64
  void PrefetchColdWeights();
#endif
  // The Q8 cold-expert computation of RunColdDecodeStep as one pool job: see its definition. Returns the microseconds
  // until every gate/up item was done.
  int64_t RunColdDecodeFusedQ8(const MoEPackedColdGroup* groups, int num_groups, const int* group_route_base,
                               int nrows);
  // RunColdDecodeStep for EXL3 experts as one dataflow pool job: see its definition. Returns the microseconds until
  // every gate/up block was done.
  int64_t RunColdDecodeExl3(const MoEPackedColdGroup* groups, int num_groups, const int* group_route_base, int nrows);
};

namespace {

#if defined(_WIN32)
class MoEPackedMappedPrefetchService final {
 public:
  static MoEPackedMappedPrefetchService& Instance() {
    // Process lifetime so static sessions torn down at exit never call Shutdown() on a destroyed singleton;
    // explicit Shutdown() still joins the worker whenever the last offload state unregisters.
    static MoEPackedMappedPrefetchService* svc = new MoEPackedMappedPrefetchService();
    return *svc;
  }

  ~MoEPackedMappedPrefetchService() {
    if (state_) {
      {
        std::lock_guard<std::mutex> lk(state_->mu);
        state_->stop = true;
        state_->queue.clear();
      }
      state_->cv.notify_all();
    }
    if (worker_.joinable()) {
      worker_.detach();
    }
  }

  void Post(std::vector<WIN32_MEMORY_RANGE_ENTRY>&& ranges, int memory_priority,
            std::shared_ptr<std::atomic<uint64_t>> completed_gen = nullptr, uint64_t target_gen = 0) {
    if (ranges.empty()) return;
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    if (!state_) {
      state_ = std::make_shared<State>();
    }
    std::lock_guard<std::mutex> lk(state_->mu);
    if (!worker_.joinable()) {
      state_->stop = false;
      auto st = state_;
      worker_ = std::thread([st]() { Loop(st); });
    }
    constexpr size_t kMaxQueued = 4;
    if (state_->queue.size() >= kMaxQueued) {
      state_->queue.pop_front();
    }
    state_->queue.push_back(Request{std::move(ranges), memory_priority, std::move(completed_gen), target_gen});
    state_->cv.notify_one();
  }

  void Shutdown() noexcept {
    std::thread to_join;
    std::shared_ptr<State> retiring_state;
    {
      std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
      if (!worker_.joinable()) return;
      to_join = std::move(worker_);
      // Detach this generation's State so a concurrent Post() creates a fresh worker/State and cannot clear stop.
      retiring_state = std::move(state_);
      if (retiring_state) {
        {
          std::lock_guard<std::mutex> lk(retiring_state->mu);
          retiring_state->stop = true;
          retiring_state->queue.clear();
        }
        retiring_state->cv.notify_all();
      }
    }
    if (to_join.joinable()) {
      to_join.join();
    }
  }

 private:
  struct Request {
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    int memory_priority{0};
    std::shared_ptr<std::atomic<uint64_t>> completed_gen;
    uint64_t target_gen{0};
  };

  struct State {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Request> queue;
    bool stop{false};
  };

  MoEPackedMappedPrefetchService() = default;

  static void Loop(std::shared_ptr<State> state) {
    qmoe::NameCurrentThread("moepacked-pf");
    int cur_prio = -1;
    for (;;) {
      Request req;
      {
        std::unique_lock<std::mutex> lk(state->mu);
        state->cv.wait(lk, [&state]() { return state->stop || !state->queue.empty(); });
        if (state->stop) return;
        req = std::move(state->queue.front());
        state->queue.pop_front();
      }
      const int target_prio = req.memory_priority > 0 ? req.memory_priority : MEMORY_PRIORITY_NORMAL;
      if (target_prio != cur_prio) {
        MEMORY_PRIORITY_INFORMATION info{};
        info.MemoryPriority = static_cast<ULONG>(target_prio);
        static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &info, sizeof(info)));
        cur_prio = target_prio;
      }
      const BOOL ok = PrefetchVirtualMemory(GetCurrentProcess(), static_cast<ULONG_PTR>(req.ranges.size()),
                                            req.ranges.data(), 0);
      if (ok && req.completed_gen && req.target_gen > 0) {
        uint64_t cur = req.completed_gen->load(std::memory_order_relaxed);
        while (cur < req.target_gen &&
               !req.completed_gen->compare_exchange_weak(cur, req.target_gen, std::memory_order_release,
                                                         std::memory_order_relaxed)) {
        }
      }
    }
  }

  std::mutex lifecycle_mu_;
  std::shared_ptr<State> state_;
  std::thread worker_;
};

std::mutex g_moepacked_mapped_layers_mu;
std::map<std::pair<const void*, int64_t>, const MoEPackedOffloadState*> g_moepacked_mapped_layers;
#endif

// Nonzero while the doorbell service runs a layer's cold experts on the CPU. The promotion copy pacer reads it to keep
// promotion DMA out of the windows in which the CPU experts need the host DRAM bandwidth.
std::atomic<int> g_moe_packed_cpu_busy{0};

class MoEPackedDoorbellService {
 public:
  static MoEPackedDoorbellService& Instance() {
    static MoEPackedDoorbellService svc;
    return svc;
  }

  // Register and Unregister hold lifecycle_mu_ for the whole transition, so a new worker is never started before a
  // retiring one has been joined and the shared staging and CPU pool are never torn down while any offload state
  // (including prefill-only states that do not run the doorbell worker) remains alive. The worker only takes mu_.
  void Register(MoEPackedOffloadState* state, bool enable_doorbell) {
    if (!state) return;
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    if (std::find(live_states_.begin(), live_states_.end(), state) == live_states_.end()) {
      live_states_.push_back(state);
    }
    if (enable_doorbell) {
      if (std::find(states_.begin(), states_.end(), state) == states_.end()) {
        states_.push_back(state);
      }
      if (!worker_.joinable()) {
        stop_.store(false, std::memory_order_release);
        worker_ = std::thread([this]() { Loop(); });
      }
    }
  }

  void Unregister(MoEPackedOffloadState* state) {
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    std::thread to_join;
    bool release_shared = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      states_.erase(std::remove(states_.begin(), states_.end(), state), states_.end());
      const size_t prev_live = live_states_.size();
      live_states_.erase(std::remove(live_states_.begin(), live_states_.end(), state), live_states_.end());
      for (auto* st : live_states_) {
        if (st->next_layer == state) st->next_layer = nullptr;
      }
      if (states_.empty() && worker_.joinable()) {
        stop_.store(true, std::memory_order_release);
        to_join = std::move(worker_);
      }
      release_shared = (live_states_.size() < prev_live && live_states_.empty());
    }
    if (to_join.joinable()) {
      to_join.join();
    }
    if (release_shared) {
      MoEPackedSharedPrefillWaveStaging::ReleaseAllDevices();
      MoEPackedSharedPeerPrefillEngine::ReleaseAll();
#if defined(_WIN32)
      MoEPackedMappedPrefetchService::Instance().Shutdown();
#endif
      MoEPackedParallelPool::Instance().Shutdown();
    }
  }

  // Returns false, and leaves everything running, while any offload state is alive.
  bool ShutdownIfIdle() noexcept {
    try {
      std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
      std::thread to_join;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (!live_states_.empty()) {
          return false;
        }
        if (worker_.joinable()) {
          stop_.store(true, std::memory_order_release);
          to_join = std::move(worker_);
        }
      }
      if (to_join.joinable()) {
        to_join.join();
      }
      MoEPackedSharedPrefillWaveStaging::ReleaseAllDevices();
      MoEPackedSharedPeerPrefillEngine::ReleaseAll();
#if defined(_WIN32)
      MoEPackedMappedPrefetchService::Instance().Shutdown();
#endif
      MoEPackedParallelPool::Instance().Shutdown();
      return true;
    } catch (...) {
      return false;
    }
  }

  void WaitUntilDoorbellIdle() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
  }

  Status EnsureDecodePinned(MoEPackedOffloadState* state, uint64_t policy_pinned_limit) {
    if (!state) return Status::OK();
    std::lock_guard<std::mutex> lk(mu_);
    if (state->h_decode_pinned != nullptr) return Status::OK();
    if (state->d_decode_ws) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(state->d_decode_ws.get(), 0, sizeof(int))));
    }
    return state->TryAllocateDecodePinned(policy_pinned_limit);
  }

  void ReclaimSessionDecodePinned(
      const onnxruntime::cuda::QMoESessionController* controller,
      cudaStream_t stream) {
    if (!controller) return;
    if (stream) {
      static_cast<void>(cudaStreamSynchronize(stream));
    }
    std::lock_guard<std::mutex> lk(mu_);
    bool any_freed = false;
    for (MoEPackedOffloadState* st : states_) {
      if (st && st->session_controller.get() == controller && st->h_decode_pinned != nullptr) {
        if (st->d_decode_ws) {
          static_cast<void>(cudaMemset(st->d_decode_ws.get(), 0, sizeof(int)));
        }
        st->FreeDecodePinned();
        any_freed = true;
      }
    }
    if (any_freed) {
      const_cast<onnxruntime::cuda::QMoESessionController*>(controller)->BumpGraphGeneration();
    }
  }

 private:
  MoEPackedDoorbellService() = default;
  ~MoEPackedDoorbellService() {
    stop_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.detach();
  }

  void Loop() {
    qmoe::NameCurrentThread("moepacked-db");
#if defined(_WIN32)
    qmoe::ConfigureWindowsCpuExpertThread();
    bool raised_priority = false;
    int init_threads = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!states_.empty() && states_.front() != nullptr) {
        init_threads = states_.front()->cpu_threads;
      }
    }
    const int cpu0 = MoEPackedParallelPool::Instance().CpuForWorker(
        MoEPackedParallelPool::ResolveThreads(init_threads), 0);
    if (cpu0 >= 0 && cpu0 < static_cast<int>(sizeof(DWORD_PTR) * 8)) {
      static_cast<void>(SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu0));
    }
#endif
    auto last_active = std::chrono::steady_clock::now();
    for (;;) {
      if (stop_.load(std::memory_order_acquire)) return;
#if defined(_WIN32)
      qmoe::UpdateWindowsCpuExpertThreadPriority(raised_priority);
#endif
      bool did_work = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (MoEPackedOffloadState* st : states_) {
          if (!st || !st->h_decode_pinned) continue;
          // The sequence only advances, so inequality is a wrap-safe test for a new doorbell.
          const int32_t seq = *static_cast<volatile const int32_t*>(&st->h_decode_pinned->doorbell_seq);
          if (seq != st->last_seen_seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            st->last_seen_seq = seq;
            g_moe_packed_cpu_busy.store(1, std::memory_order_release);
            st->RunColdDecodeStep();
            g_moe_packed_cpu_busy.store(0, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_release);
            *static_cast<volatile int32_t*>(&st->h_decode_pinned->doorbell_done) = seq;
#if ORT_MOE_PACKED_CPU_X86_64
            if (st->temporal_prefetch_count && !st->InWarmup()) {
              if (!st->next_layer_resolved) {
                for (auto* other : states_) {
                  if (other->session_controller == st->session_controller && other->layer_index == st->layer_index + 1) {
                    st->next_layer = other;
                    break;
                  }
                }
                st->next_layer_resolved = true;
              }
              if (st->next_layer) st->next_layer->PrefetchColdWeights();
            }
#endif
            if (st->prefill_touched_evictable.exchange(false, std::memory_order_relaxed) &&
                !st->decode_touched_evictable_experts.empty()) {
              onnxruntime::cuda::QMoESessionController::EvictUploadedHostPages(
                  st->EffectiveOwner()->source_desc, st->decode_touched_evictable_experts);
              st->decode_touched_evictable_experts.clear();
            }
            did_work = true;
          }
        }
      }
      if (did_work) {
        last_active = std::chrono::steady_clock::now();
      } else {
        if (std::chrono::steady_clock::now() - last_active > std::chrono::milliseconds(50)) {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        } else {
#if ORT_MOE_PACKED_CPU_X86_64
          _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
          __yield();
#elif defined(__aarch64__) && defined(__GNUC__)
          __asm__ __volatile__("yield" ::: "memory");
#endif
        }
      }
    }
  }

  std::mutex lifecycle_mu_;
  std::mutex mu_;
  std::vector<MoEPackedOffloadState*> live_states_;
  std::vector<MoEPackedOffloadState*> states_;
  std::atomic<bool> stop_{false};
  std::thread worker_;
};

// Overlaps 15-core AVX-512 VNNI CPU execution of light-token cold experts with PCIe H2D wave streaming
// of heavy-token cold experts during prefill, utilizing both DDR5 and PCIe bandwidth simultaneously.
class MoEPackedPrefillCpuSplitRunner {
 public:
  static constexpr int kMaxCpuSplitRoutes = 12288;
  static constexpr int kMaxRoutesPerExpert = 128;
  static constexpr int kMaxInterQ8Blocks = 64;  // supports inter_size <= 2048

  // One runner per device: the prefill of a device holds that device's MoEPackedSharedPrefillWaveStaging::mu around
  // every use, and its stream synchronizes on the top-k readback before the host writes the buffers again.
  static MoEPackedPrefillCpuSplitRunner& ForDevice(int device_id) {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    auto& entry = Registry()[device_id];
    if (!entry) entry.reset(new MoEPackedPrefillCpuSplitRunner());
    return *entry;
  }

  template <typename Fn>
  static void ForEachDevice(Fn&& fn) {
    std::lock_guard<std::mutex> lk(RegistryMutex());
    for (auto& [device, entry] : Registry()) {
      if (entry) fn(*entry);
    }
  }

  bool EnsureHostBuffers(int device_id, int chunk_rows, int hidden_size) {
    std::lock_guard<std::mutex> lk(buf_mu_);
    const size_t need_in_elems = static_cast<size_t>(chunk_rows) * static_cast<size_t>(hidden_size);
    const size_t need_fc2_elems = static_cast<size_t>(kMaxCpuSplitRoutes) * static_cast<size_t>(hidden_size);
    if (device_id == buf_device_id_ && need_in_elems <= cap_in_elems_ && need_fc2_elems <= cap_fc2_elems_ &&
        h_in_bf16_ != nullptr) {
      return true;
    }
    const size_t in_rows_alloc = std::max<size_t>(static_cast<size_t>(chunk_rows), 4096);
    const size_t alloc_in_elems = in_rows_alloc * static_cast<size_t>(hidden_size);
    const size_t in_bytes = AlignUp256(alloc_in_elems * sizeof(uint16_t));
    const size_t fc2_bytes = AlignUp256(need_fc2_elems * sizeof(uint16_t));
    const size_t route_bytes = AlignUp256(static_cast<size_t>(kMaxCpuSplitRoutes) * sizeof(int32_t));
    const size_t total_alloc = in_bytes + fc2_bytes + route_bytes;
    uint8_t* slab = HostVmmSlabPool::Instance().SubAlloc(device_id, total_alloc);
    if (!slab) {
      if (owned_pinned_ != nullptr) {
        static_cast<void>(cudaFreeHost(owned_pinned_));
        owned_pinned_ = nullptr;
      }
      if (cudaHostAlloc(reinterpret_cast<void**>(&owned_pinned_), total_alloc, cudaHostAllocPortable) != cudaSuccess) {
        return false;
      }
      slab = owned_pinned_;
    }
    h_in_bf16_ = reinterpret_cast<uint16_t*>(slab);
    h_fc2_bf16_ = reinterpret_cast<uint16_t*>(slab + in_bytes);
    h_routes_ = reinterpret_cast<int32_t*>(slab + in_bytes + fc2_bytes);
    cap_in_elems_ = alloc_in_elems;
    cap_fc2_elems_ = need_fc2_elems;
    buf_device_id_ = device_id;
    return true;
  }

  uint16_t* HostInBf16() const noexcept { return h_in_bf16_; }
  const uint16_t* HostFc2Bf16() const noexcept { return h_fc2_bf16_; }
  int32_t* HostRoutes() const noexcept { return h_routes_; }

  void StartJob(const MoEPackedOffloadState* st, int chunk_rows, int k,
                std::vector<int>&& experts, std::vector<int>&& offsets, int total_cpu_routes) {
    EnsureWorkerStarted();
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_st_ = st;
      job_chunk_rows_ = chunk_rows;
      job_k_ = k;
      job_experts_ = std::move(experts);
      job_offsets_ = std::move(offsets);
      job_total_routes_ = total_cpu_routes;
      done_ = false;
      has_job_ = true;
    }
    cv_start_.notify_one();
  }

  void Wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return done_; });
  }

  // Drops the host buffers once no job uses them. They can live in host-VMM slabs, which are released when the last
  // offload state goes away.
  void ReleaseHostBuffers() noexcept {
    Wait();
    std::lock_guard<std::mutex> lk(buf_mu_);
    h_in_bf16_ = nullptr;
    h_fc2_bf16_ = nullptr;
    h_routes_ = nullptr;
    cap_in_elems_ = 0;
    cap_fc2_elems_ = 0;
    buf_device_id_ = -1;
    if (owned_pinned_ != nullptr) {
      static_cast<void>(cudaFreeHost(owned_pinned_));
      owned_pinned_ = nullptr;
    }
  }

  // Stops the worker thread and drops the buffers while no offload state is alive; the next job starts a new worker.
  void Shutdown() noexcept {
    ReleaseHostBuffers();
    std::thread to_join;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      to_join = std::move(worker_);
    }
    cv_start_.notify_all();
    if (to_join.joinable()) to_join.join();
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = false;
  }

  // Static destruction can run under the loader lock or after the CUDA runtime has unloaded, so it neither joins nor
  // calls CUDA; ShutdownMoEPackedBackgroundServices stops the worker before the provider library unloads.
  ~MoEPackedPrefillCpuSplitRunner() {
    if (worker_.joinable()) worker_.detach();
  }

 private:
  MoEPackedPrefillCpuSplitRunner() = default;

  static std::mutex& RegistryMutex() {
    static std::mutex m;
    return m;
  }

  static std::map<int, std::unique_ptr<MoEPackedPrefillCpuSplitRunner>>& Registry() {
    static std::map<int, std::unique_ptr<MoEPackedPrefillCpuSplitRunner>> registry;
    return registry;
  }

  void EnsureWorkerStarted() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!worker_.joinable()) {
      worker_ = std::thread([this]() { WorkerLoop(); });
    }
  }

  void WorkerLoop() {
#if defined(_WIN32)
    qmoe::ConfigureWindowsCpuExpertThread();
    bool raised_priority = false;
#endif
    std::vector<int> tok_to_compact;
    std::vector<int> unique_tokens;
    std::vector<gguf_quant::GgufQ8Block> x_q8;

    while (true) {
      const MoEPackedOffloadState* st = nullptr;
      int chunk_rows = 0;
      int k = 0;
      int total_routes = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() { return stop_ || has_job_; });
        if (stop_) return;
        st = job_st_;
        chunk_rows = job_chunk_rows_;
        k = job_k_;
        total_routes = job_total_routes_;
        has_job_ = false;
      }
#if defined(_WIN32)
      qmoe::UpdateWindowsCpuExpertThreadPriority(raised_priority);
#endif

      if (st != nullptr && total_routes > 0 && !job_experts_.empty()) {
        const int hidden_size = st->hidden_size;
        const int inter_size = st->inter_size;
        const int q8_blocks_hidden = hidden_size / 32;
        const int q8_blocks_inter = inter_size / 32;
        tok_to_compact.assign(static_cast<size_t>(chunk_rows), -1);
        unique_tokens.clear();
        unique_tokens.reserve(static_cast<size_t>(std::min(chunk_rows, total_routes)));
        for (int i = 0; i < total_routes; ++i) {
          const int trow = h_routes_[i] / k;
          if (trow >= 0 && trow < chunk_rows && tok_to_compact[static_cast<size_t>(trow)] < 0) {
            tok_to_compact[static_cast<size_t>(trow)] = static_cast<int>(unique_tokens.size());
            unique_tokens.push_back(trow);
          }
        }
        const int n_unique = static_cast<int>(unique_tokens.size());
        if (x_q8.size() < static_cast<size_t>(n_unique * q8_blocks_hidden)) {
          x_q8.resize(static_cast<size_t>(n_unique * q8_blocks_hidden));
        }
#if ORT_MOE_PACKED_CPU_X86_64
        const bool use_avx512 = UseAvx512VnniCpuKernels();
#endif
        MoEPackedParallelPool::Instance().ParallelFor(st->cpu_threads, n_unique, [&](int u_idx) {
          const int trow = unique_tokens[static_cast<size_t>(u_idx)];
          const uint16_t* src = h_in_bf16_ + static_cast<size_t>(trow) * hidden_size;
          alignas(64) float row_f32[kMoEPackedMaxHiddenSize];
#if ORT_MOE_PACKED_CPU_X86_64
          if (use_avx512) {
            moe_packed_cpu::ConvertActRowToFloatAvx512(src, true, hidden_size, row_f32, nullptr);
          } else
#endif
          {
            for (int c = 0; c < hidden_size; ++c) {
              row_f32[c] = gguf_quant::Bf16BitsToFloatCpu(src[c]);
            }
          }
#if ORT_MOE_PACKED_CPU_X86_64
          QuantizeRowQ8BestCpu(row_f32, hidden_size, x_q8.data() + static_cast<size_t>(u_idx) * q8_blocks_hidden);
#else
          gguf_quant::QuantizeRowQ8Cpu(row_f32, hidden_size, x_q8.data() + static_cast<size_t>(u_idx) * q8_blocks_hidden);
#endif
        });

        const int n_exp = static_cast<int>(job_experts_.size());
        MoEPackedParallelPool::Instance().ParallelFor(st->cpu_threads, n_exp, [&](int e_idx) {
          const int exp = job_experts_[static_cast<size_t>(e_idx)];
          const int r_begin = job_offsets_[static_cast<size_t>(e_idx)];
          const int R = job_offsets_[static_cast<size_t>(e_idx + 1)] - r_begin;
          if (R <= 0 || R > kMaxRoutesPerExpert) return;

          const gguf_quant::GgufQ8Block* x_ptrs[kMaxRoutesPerExpert];
          for (int r = 0; r < R; ++r) {
            const int trow = h_routes_[r_begin + r] / k;
            const int u_idx = tok_to_compact[static_cast<size_t>(trow)];
            x_ptrs[r] = x_q8.data() + static_cast<size_t>(u_idx) * q8_blocks_hidden;
          }

          const uint8_t* exp_gate = st->ColdGatePtr(exp);
          const uint8_t* exp_up = st->ColdUpPtr(exp);
          const uint8_t* exp_down = st->ColdDownPtr(exp);

          constexpr int kTileCh = 64;
          thread_local std::vector<gguf_quant::GgufQ8Block> tl_inter_q8;
          thread_local std::vector<float> tl_gate_tile;
          thread_local std::vector<float> tl_up_tile;
          if (tl_inter_q8.size() < static_cast<size_t>(R * q8_blocks_inter)) {
            tl_inter_q8.resize(static_cast<size_t>(kMaxRoutesPerExpert * kMaxInterQ8Blocks));
          }
          if (tl_gate_tile.size() < static_cast<size_t>(R * kTileCh)) {
            tl_gate_tile.resize(static_cast<size_t>(kMaxRoutesPerExpert * kTileCh));
            tl_up_tile.resize(static_cast<size_t>(kMaxRoutesPerExpert * kTileCh));
          }
          auto inter_row = [&](int r) { return tl_inter_q8.data() + static_cast<size_t>(r * q8_blocks_inter); };
          auto g_tile = [&](int r) { return tl_gate_tile.data() + static_cast<size_t>(r * kTileCh); };
          auto u_tile = [&](int r) { return tl_up_tile.data() + static_cast<size_t>(r * kTileCh); };

          for (int ch0 = 0; ch0 < inter_size; ch0 += kTileCh) {
            const int ch_end = std::min(inter_size, ch0 + kTileCh);
            const int tile_ch = ch_end - ch0;
            for (int j = ch0; j + 2 <= ch_end; j += 2) {
              const int lj = j - ch0;
              const uint8_t* g0 = exp_gate + static_cast<size_t>(j) * st->gate_row_bytes;
              const uint8_t* u0 = exp_up + static_cast<size_t>(j) * st->up_row_bytes;
              const uint8_t* g1 = g0 + st->gate_row_bytes;
              const uint8_t* u1 = u0 + st->up_row_bytes;
              int r = 0;
              for (; r + 4 <= R; r += 4) {
                float ga[2], ua[2], gb[2], ub[2], gc[2], uc[2], gd[2], ud[2];
#if ORT_MOE_PACKED_CPU_X86_64
                VecDotGateUpRow2xQ8Batch4BestCpu(
                    st->gate_type, g0, g1, st->up_type, u0, u1,
                    x_ptrs[r + 0], x_ptrs[r + 1], x_ptrs[r + 2], x_ptrs[r + 3],
                    hidden_size, ga, ua, gb, ub, gc, uc, gd, ud);
#else
                gguf_quant::VecDotGgufGateUpRow2xQ8Batch4Cpu(
                    st->gate_type, g0, g1, st->up_type, u0, u1,
                    x_ptrs[r + 0], x_ptrs[r + 1], x_ptrs[r + 2], x_ptrs[r + 3],
                    hidden_size, ga, ua, gb, ub, gc, uc, gd, ud);
#endif
                g_tile(r + 0)[lj + 0] = ga[0];
                g_tile(r + 0)[lj + 1] = ga[1];
                u_tile(r + 0)[lj + 0] = ua[0];
                u_tile(r + 0)[lj + 1] = ua[1];
                g_tile(r + 1)[lj + 0] = gb[0];
                g_tile(r + 1)[lj + 1] = gb[1];
                u_tile(r + 1)[lj + 0] = ub[0];
                u_tile(r + 1)[lj + 1] = ub[1];
                g_tile(r + 2)[lj + 0] = gc[0];
                g_tile(r + 2)[lj + 1] = gc[1];
                u_tile(r + 2)[lj + 0] = uc[0];
                u_tile(r + 2)[lj + 1] = uc[1];
                g_tile(r + 3)[lj + 0] = gd[0];
                g_tile(r + 3)[lj + 1] = gd[1];
                u_tile(r + 3)[lj + 0] = ud[0];
                u_tile(r + 3)[lj + 1] = ud[1];
              }
              for (; r + 2 <= R; r += 2) {
                float ga[2], ua[2], gb[2], ub[2];
#if ORT_MOE_PACKED_CPU_X86_64
                VecDotGateUpRow2xQ8Batch2BestCpu(
                    st->gate_type, g0, g1, st->up_type, u0, u1,
                    x_ptrs[r + 0], x_ptrs[r + 1], hidden_size, ga, ua, gb, ub);
#else
                gguf_quant::VecDotGgufGateUpRow2xQ8Batch2Cpu(
                    st->gate_type, g0, g1, st->up_type, u0, u1,
                    x_ptrs[r + 0], x_ptrs[r + 1], hidden_size, ga, ua, gb, ub);
#endif
                g_tile(r + 0)[lj + 0] = ga[0];
                g_tile(r + 0)[lj + 1] = ga[1];
                u_tile(r + 0)[lj + 0] = ua[0];
                u_tile(r + 0)[lj + 1] = ua[1];
                g_tile(r + 1)[lj + 0] = gb[0];
                g_tile(r + 1)[lj + 1] = gb[1];
                u_tile(r + 1)[lj + 0] = ub[0];
                u_tile(r + 1)[lj + 1] = ub[1];
              }
              for (; r < R; ++r) {
                float g2[2], u2[2];
#if ORT_MOE_PACKED_CPU_X86_64
                VecDotGateUpRow2xQ8BestCpu(
                    st->gate_type, g0, g1, st->up_type, u0, u1, x_ptrs[r], hidden_size, g2, u2);
#else
                gguf_quant::VecDotGgufGateUpRow2xQ8Cpu(
                    st->gate_type, g0, g1, st->up_type, u0, u1, x_ptrs[r], hidden_size, g2, u2);
#endif
                g_tile(r)[lj + 0] = g2[0];
                g_tile(r)[lj + 1] = g2[1];
                u_tile(r)[lj + 0] = u2[0];
                u_tile(r)[lj + 1] = u2[1];
              }
            }
            alignas(64) float swiglu_tile[kTileCh];
            for (int r = 0; r < R; ++r) {
#if ORT_MOE_PACKED_CPU_X86_64
              if (use_avx512) {
                moe_packed_cpu::SwiGLURoundActAvx512(g_tile(r), u_tile(r), true, tile_ch, swiglu_tile);
              } else
#endif
              {
                for (int c = 0; c < tile_ch; ++c) {
                  const float gv = RoundToActivationType(g_tile(r)[c], true);
                  const float uv = RoundToActivationType(u_tile(r)[c], true);
                  swiglu_tile[c] = RoundToActivationType(uv * (gv / (1.0f + std::exp(-gv))), true);
                }
              }
#if ORT_MOE_PACKED_CPU_X86_64
              QuantizeRowQ8BestCpu(swiglu_tile, tile_ch, inter_row(r) + (ch0 / 32));
#else
              gguf_quant::QuantizeRowQ8Cpu(swiglu_tile, tile_ch, inter_row(r) + (ch0 / 32));
#endif
            }
          }

          for (int col = 0; col + 4 <= hidden_size; col += 4) {
            const uint8_t* dr0 = exp_down + static_cast<size_t>(col + 0) * st->down_row_bytes;
            const uint8_t* dr1 = exp_down + static_cast<size_t>(col + 1) * st->down_row_bytes;
            const uint8_t* dr2 = exp_down + static_cast<size_t>(col + 2) * st->down_row_bytes;
            const uint8_t* dr3 = exp_down + static_cast<size_t>(col + 3) * st->down_row_bytes;
            int r = 0;
            for (; r + 4 <= R; r += 4) {
              float oa[4], ob[4], oc[4], od[4];
#if ORT_MOE_PACKED_CPU_X86_64
              VecDotRow4xQ8Batch4BestCpu(
                  st->down_type, dr0, dr1, dr2, dr3,
                  inter_row(r + 0), inter_row(r + 1), inter_row(r + 2), inter_row(r + 3),
                  inter_size, oa, ob, oc, od);
#else
              gguf_quant::VecDotGgufRow4xQ8Batch4Cpu(
                  st->down_type, dr0, dr1, dr2, dr3,
                  inter_row(r + 0), inter_row(r + 1), inter_row(r + 2), inter_row(r + 3),
                  inter_size, oa, ob, oc, od);
#endif
              const float* outs[4] = {oa, ob, oc, od};
              for (int sr = 0; sr < 4; ++sr) {
                uint16_t* dst = h_fc2_bf16_ + static_cast<size_t>(r_begin + r + sr) * hidden_size + col;
                for (int mc = 0; mc < 4; ++mc) dst[mc] = FloatToBf16Bits(outs[sr][mc]);
              }
            }
            for (; r + 2 <= R; r += 2) {
              float oa[4], ob[4];
#if ORT_MOE_PACKED_CPU_X86_64
              VecDotRow4xQ8Batch2BestCpu(
                  st->down_type, dr0, dr1, dr2, dr3,
                  inter_row(r + 0), inter_row(r + 1), inter_size, oa, ob);
#else
              gguf_quant::VecDotGgufRow4xQ8Batch2Cpu(
                  st->down_type, dr0, dr1, dr2, dr3,
                  inter_row(r + 0), inter_row(r + 1), inter_size, oa, ob);
#endif
              uint16_t* dst0 = h_fc2_bf16_ + static_cast<size_t>(r_begin + r + 0) * hidden_size + col;
              uint16_t* dst1 = h_fc2_bf16_ + static_cast<size_t>(r_begin + r + 1) * hidden_size + col;
              for (int mc = 0; mc < 4; ++mc) {
                dst0[mc] = FloatToBf16Bits(oa[mc]);
                dst1[mc] = FloatToBf16Bits(ob[mc]);
              }
            }
            for (; r < R; ++r) {
              float o4[4];
#if ORT_MOE_PACKED_CPU_X86_64
              VecDotRow4xQ8BestCpu(st->down_type, dr0, dr1, dr2, dr3, inter_row(r), inter_size, o4);
#else
              gguf_quant::VecDotGgufRow4xQ8Cpu(st->down_type, dr0, dr1, dr2, dr3, inter_row(r), inter_size, o4);
#endif
              uint16_t* dst = h_fc2_bf16_ + static_cast<size_t>(r_begin + r) * hidden_size + col;
              for (int mc = 0; mc < 4; ++mc) dst[mc] = FloatToBf16Bits(o4[mc]);
            }
          }
          (void)q8_blocks_inter;
        });
      }

      {
        std::lock_guard<std::mutex> lk(mu_);
        done_ = true;
      }
      cv_done_.notify_one();
    }
  }

  std::mutex buf_mu_;
  int buf_device_id_{-1};
  size_t cap_in_elems_{0};
  size_t cap_fc2_elems_{0};
  uint8_t* owned_pinned_{nullptr};
  uint16_t* h_in_bf16_{nullptr};
  uint16_t* h_fc2_bf16_{nullptr};
  int32_t* h_routes_{nullptr};

  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  bool stop_{false};
  bool has_job_{false};
  bool done_{true};
  const MoEPackedOffloadState* job_st_{nullptr};
  int job_chunk_rows_{0};
  int job_k_{0};
  std::vector<int> job_experts_;
  std::vector<int> job_offsets_;
  int job_total_routes_{0};
  std::thread worker_;
};

// Session-aware async decode expert promotion & elastic VMM slot lender.
// Candidates are selected on a background worker after a decode replay; their PCIe copies run on a dedicated stream
// overlapping the next target replay, and the incoming experts are mapped by a later replay once the copies landed,
// so no target or drafter launch ever waits for a promotion.
class MoEPackedDecodePromoManager {
 public:
  static MoEPackedDecodePromoManager& Instance() {
    static MoEPackedDecodePromoManager mgr;
    return mgr;
  }

  // The worker is joined when the last offload state unregisters. A static destructor that still finds it (the process
  // exits with a live session) must not join it under the loader lock, nor let ~thread terminate the process.
  ~MoEPackedDecodePromoManager() {
    if (promo_worker_.joinable()) promo_worker_.detach();
  }

  void Register(MoEPackedOffloadState* st) {
    if (!st) return;
    std::lock_guard<std::mutex> lk(mu_);
    states_.push_back(st);
  }

  void Unregister(MoEPackedOffloadState* st) {
    if (!st) return;
    std::thread to_join;
    {
      std::unique_lock<std::mutex> lk(mu_);
      DrainLocked(lk);
      states_.erase(std::remove(states_.begin(), states_.end(), st), states_.end());
      if (states_.empty()) {
        const std::string res_env = GetEnvironmentVar("ORT_QMOE_SHARED_RESIDENT_LOG");
        if (!res_env.empty() && res_env != "0") {
          std::fprintf(stderr,
                       "QMoEOffload promotions batches=%llu items=%llu late_replays=%llu paced=%d "
                       "cross_layer=%llu shared_spares=%llu mapped_swaps=%llu verified_items=%llu "
                       "select_us=%llu issue_us=%llu\n",
                       static_cast<unsigned long long>(mapped_batches_),
                       static_cast<unsigned long long>(mapped_items_),
                       static_cast<unsigned long long>(late_replays_), PacedCopies() ? 1 : 0,
                       static_cast<unsigned long long>(cross_layer_items_),
                       static_cast<unsigned long long>(shared_spare_items_),
                       static_cast<unsigned long long>(mapped_swap_items_),
                       static_cast<unsigned long long>(verified_items_),
                       static_cast<unsigned long long>(select_us_.load()),
                       static_cast<unsigned long long>(issue_us_.load()));
        }
        if (promo_worker_.joinable()) {
          promo_stop_ = true;
          promo_cv_.notify_all();
          to_join = std::move(promo_worker_);
        }
        ReleaseResourcesLocked();
      }
    }
    if (to_join.joinable()) {
      to_join.join();
    }
    bool release_slabs = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      release_slabs = states_.empty();
    }
    if (release_slabs) {
      // The prefill CPU-split runners may hold buffers inside the slabs; they take their own locks, so not under mu_.
      MoEPackedPrefillCpuSplitRunner::ForEachDevice([](MoEPackedPrefillCpuSplitRunner& runner) {
        runner.ReleaseHostBuffers();
      });
      std::lock_guard<std::mutex> lk(mu_);
      if (states_.empty()) {
        HostVmmSlabPool::Instance().ReleaseAll();
      }
    }
  }

  // `allow_async` is true only for decode CUDA graph replays. Promotions then advance through a non-blocking two-phase
  // protocol so their PCIe copies never sit in the copy-engine queue ahead of the next cycle's small control copies:
  //   phase A (this replay): unmap the victims from d_expert_to_slot on the target stream, then the worker issues the
  //            victim D2H swaps + incoming H2D copies behind that table upload, overlapping the target graph;
  //   phase B (a later replay, once the copies landed): map the incoming experts.
  // Any other run (prefill, eager decode, capture) drains pending work synchronously.
  Status BeforeRun(const onnxruntime::cuda::QMoESessionController* ctrl, cudaStream_t stream, bool allow_async = false) {
    if (!ctrl || !stream) return Status::OK();
    std::unique_lock<std::mutex> lk(mu_);
    bool counted_owner_replay = false;
    if (allow_async && promo_ctrl_ == ctrl) {
      promo_owner_replays_in_flight_.fetch_add(1, std::memory_order_acq_rel);
      counted_owner_replay = true;
    }
    bool succeeded = false;
    auto clear_on_failure = [this, &counted_owner_replay, &succeeded](bool* active) noexcept {
      if (*active && counted_owner_replay && !succeeded) {
        if (promo_owner_replays_in_flight_.load(std::memory_order_relaxed) > 0) {
          promo_owner_replays_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        }
      }
    };
    bool hold_flag = true;
    std::unique_ptr<bool, decltype(clear_on_failure)> flag_guard(&hold_flag, clear_on_failure);

    if (phase_ == PromoPhase::kNone || promo_ctrl_ != ctrl) {
      succeeded = true;
      return Status::OK();
    }
    if (!allow_async) {
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture != cudaStreamCaptureStatusNone) {
        succeeded = true;
        return Status::OK();
      }
      const bool drained = DrainLocked(lk);
      succeeded = drained;
      return drained ? Status::OK()
                     : ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked could not drain pending expert promotions");
    }
    if (phase_ == PromoPhase::kFailed) {
      RollbackPendingLocked();
      succeeded = true;
      return Status::OK();
    }
    if (phase_ == PromoPhase::kIssued) {
      const cudaError_t q = cudaEventQuery(promo_done_event_);
      if (q == cudaErrorNotReady) {
        const uint64_t run_id = ctrl->CurrentRunId();
        if (late_run_id_ != run_id) {
          late_run_id_ = run_id;
          ++late_replays_;
        }
        succeeded = true;
        return Status::OK();
      }
      if (q != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        static_cast<void>(cudaStreamSynchronize(promo_stream_));
        RollbackPendingLocked();
        succeeded = true;
        return Status::OK();
      }
      ORT_RETURN_IF_NOT(ApplyPhaseBLocked(stream), "MoEPacked could not publish promoted slots");
      phase_ = PromoPhase::kNone;
      succeeded = true;
      return Status::OK();
    }
    if (phase_ == PromoPhase::kStaged && !promo_worker_busy_) {
      if (!ApplyPhaseALocked(stream)) {
        const bool upload_failed = !pending_.empty();
        if (upload_failed) MarkPendingTablesFailed();
        RollbackPendingLocked();
        ORT_RETURN_IF(upload_failed, "MoEPacked could not unmap expert slots before promotion");
        succeeded = true;
        return Status::OK();
      }
      phase_ = PromoPhase::kIssuing;
      job_ = PromoJob::kIssue;
      promo_worker_busy_ = true;
      promo_cv_.notify_one();
    }
    succeeded = true;
    return Status::OK();
  }

  Status AfterRun(onnxruntime::cuda::QMoESessionController* ctrl, cudaStream_t /*target_stream*/) {
    if (!ctrl) return Status::OK();
    const uint64_t run_id = ctrl->CurrentRunId();
    std::lock_guard<std::mutex> lk(mu_);
    // The graph-replay hook synchronized the target stream: decrement only for the promotion owner.
    if (promo_ctrl_ == ctrl && promo_owner_replays_in_flight_.load(std::memory_order_relaxed) > 0) {
      promo_owner_replays_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
    }
    if (ctrl->IsShuttingDown() || ctrl->RunControls().InWarmup()) return Status::OK();
    if (last_ctrl_ == ctrl && last_run_id_ == run_id) return Status::OK();
    last_ctrl_ = ctrl;
    last_run_id_ = run_id;
    if (promo_worker_busy_ || phase_ != PromoPhase::kNone) {
      return Status::OK();
    }
    bool any_miss = false;
    int dev_id = ctrl->DeviceId();
    for (MoEPackedOffloadState* st : states_) {
      if (st && st->session_controller.get() == ctrl && st->is_adaptive && st->live_resident_slots > 16 &&
          st->has_decode_misses.load(std::memory_order_relaxed)) {
        any_miss = true;
        dev_id = st->device_id;
        break;
      }
    }
    if (!any_miss) return Status::OK();

    ORT_RETURN_IF_ERROR(EnsureResourcesLocked(dev_id, size_t{64} << 20));
    if (!promo_worker_.joinable()) {
      promo_stop_ = false;
      promo_worker_ = std::thread([this]() { PromoWorkerLoop(); });
    }
    promo_ctrl_ = ctrl;
    pending_dev_id_ = dev_id;
    phase_ = PromoPhase::kSelecting;
    job_ = PromoJob::kSelect;
    promo_worker_busy_ = true;
    promo_cv_.notify_one();
    return Status::OK();
  }

 private:
  enum class PromoPhase { kNone,
                          kSelecting,
                          kStaged,
                          kIssuing,
                          kIssued,
                          kFailed };
  enum class PromoJob { kSelect,
                        kIssue };

  // ORT_MOE_PACKED_PROMO_PACE=0 issues a batch's copies at once instead of pacing them (see IssuePromotionCopies).
  static bool PacedCopies() {
    static const bool paced = GetEnvironmentVar("ORT_MOE_PACKED_PROMO_PACE") != "0";
    return paced;
  }

  // Waits until a decode replay is in flight and the CPU experts are idle, and not before `not_before`. Inside a
  // replay the wait is bounded by `max_wait_us` so that a CPU-bound replay still completes the batch; a drain
  // bypasses it.
  void WaitForPromotionCopyWindow(std::chrono::steady_clock::time_point not_before, int max_wait_us) noexcept {
    bool in_replay = false;
    std::chrono::steady_clock::time_point replay_wait_start{};
    int spins = 0;
    for (;;) {
      if (pace_bypass_.load(std::memory_order_acquire)) return;
      const auto now = std::chrono::steady_clock::now();
      if (promo_owner_replays_in_flight_.load(std::memory_order_acquire) > 0) {
        if (now >= not_before && g_moe_packed_cpu_busy.load(std::memory_order_acquire) == 0) return;
        if (!in_replay) {
          in_replay = true;
          replay_wait_start = now;
        } else if (now >= not_before && now - replay_wait_start >= std::chrono::microseconds(max_wait_us)) {
          return;
        }
      } else {
        // Between replays (draft, host work) the copies would queue ahead of the next cycle's control copies.
        in_replay = false;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        continue;
      }
      if (++spins >= 32) {
        spins = 0;
        std::this_thread::yield();
      } else {
#if ORT_MOE_PACKED_CPU_X86_64
        _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
        __yield();
#elif defined(__aarch64__) && defined(__GNUC__)
        __asm__ __volatile__("yield" ::: "memory");
#endif
      }
    }
  }

  struct PendingPromo {
    MoEPackedOffloadState* st;
    int cold_exp;
    int victim_slot;
    int old_exp;
    float gain;
    MoEPackedOffloadState* donor{nullptr};  // null for an in-layer replacement
    int destination_slot{-1};
    MoEPackedOffloadState::BackingSlot backing{};
    int64_t staged_off{-1};
    MoEPackedOffloadState::HostSlot eviction_host_slot{};
    MoEPackedOffloadState* spare_owner{};

    MoEPackedOffloadState& VictimState() const noexcept { return donor ? *donor : *st; }
  };

  MoEPackedOffloadState* FindHostSpare(MoEPackedOffloadState& donor, size_t reserve = 2) const noexcept {
    if (donor.free_host_slots.size() > reserve) return &donor;
    MoEPackedOffloadState* spare = nullptr;
    size_t most = reserve;
    for (auto* peer : states_) {
      if (peer->free_host_slots.size() > most && donor.CanShareSlotsWith(*peer)) {
        spare = peer;
        most = peer->free_host_slots.size();
      }
    }
    return spare;
  }

  void PromoWorkerLoop() {
    qmoe::NameCurrentThread("moepacked-promo");
    for (;;) {
      PromoJob job = PromoJob::kSelect;
      {
        std::unique_lock<std::mutex> lk(mu_);
        promo_cv_.wait(lk, [this] { return promo_stop_ || promo_worker_busy_; });
        if (promo_stop_) return;
        job = job_;
      }
      const auto job_start = std::chrono::steady_clock::now();
      if (job == PromoJob::kSelect) {
        SelectAndStagePromotions();
      } else {
        IssuePromotionCopies();
      }
      const auto job_us = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - job_start)
                              .count();
      (job == PromoJob::kSelect ? select_us_ : issue_us_).fetch_add(static_cast<uint64_t>(job_us), std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(mu_);
        promo_worker_busy_ = false;
      }
      promo_done_cv_.notify_all();
    }
  }

  // Cross-layer loans use only the first (non-elastic) half of a native bank. A loan can move again
  // without reallocating that bank, or return to its original index when the owner needs it.
  void SelectCrossLayerPromotions(const std::vector<MoEPackedOffloadState*>& states,
                                  const onnxruntime::cuda::QMoESessionController* ctrl,
                                  int budget, std::vector<PendingPromo>& cands) {
    struct RankedSlot {
      MoEPackedOffloadState* st;
      int index;
      float score;
    };
    std::vector<RankedSlot> incoming, victims;
    for (auto* st : states) {
      if (st->session_controller.get() != ctrl || !st->d_borrowed_weights) continue;
      const std::lock_guard lock(st->decode_scores_mutex);
      // A miss is more expensive in a layer with enough CPU work to outlast the resident GPU tiles.
      const float cost = 1.0f + 0.25f * std::min(st->exposed_misses_ema, 4.0f);
      if (st->has_decode_misses.load(std::memory_order_relaxed)) {
        const size_t first = incoming.size();
        for (int e = 0; e < st->num_experts; ++e) {
          if (st->host_expert_to_slot[e] < 0 && !st->IsPeerResident(e) && (st->share_host_spares || st->GetHostSlot(e)) &&
              st->expert_ema[e] > 1.8f) {
            incoming.push_back({st, e, st->expert_ema[e] * cost});
          }
        }
        if (incoming.size() > first + 4) {
          std::partial_sort(incoming.begin() + first, incoming.begin() + first + 4, incoming.end(),
                            [](const auto& a, const auto& b) { return a.score > b.score; });
          incoming.resize(first + 4);
        }
      }
      if (!st->share_host_spares && st->free_host_slots.size() <= 2) continue;
      const size_t first_victim = victims.size();
      const int protected_slots = st->share_host_spares ? 16 : std::max(16, st->resident_slots / 4);
      for (int s = protected_slots; s < st->num_experts; ++s) {
        if (s >= st->resident_slots / 2 && s < st->resident_slots) continue;
        const int e = st->slot_to_expert[s];
        if (e >= 0 && !st->GetHostSlot(e)) victims.push_back({st, s, st->expert_ema[e] * cost});
      }
      const size_t keep = st->share_host_spares ? static_cast<size_t>(budget)
                                                : std::min<size_t>(budget, st->free_host_slots.size() - 2);
      if (victims.size() > first_victim + keep) {
        std::partial_sort(victims.begin() + first_victim, victims.begin() + first_victim + keep, victims.end(),
                          [](const auto& a, const auto& b) { return a.score < b.score; });
        victims.resize(first_victim + keep);
      }
    }
    std::sort(incoming.begin(), incoming.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    std::sort(victims.begin(), victims.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
    for (const auto& in : incoming) {
      if (static_cast<int>(cands.size()) >= budget) break;
      for (const auto& out : victims) {
        if (out.score * 1.25f + 1.5f >= in.score) break;
        if (in.st == out.st || !in.st->CanShareSlotsWith(*out.st)) continue;
        int used_spares = 0;
        bool taken = false;
        for (const auto& pick : cands) {
          if (pick.donor == out.st) {
            ++used_spares;
            taken |= pick.victim_slot == out.index;
          }
        }
        if (taken || (!out.st->share_host_spares &&
                      static_cast<size_t>(used_spares) + 2 >= out.st->free_host_slots.size())) continue;
        const auto backing = out.st->BackingFor(out.index);
        if (!backing.banks) continue;
        int destination = backing.banks == in.st->vmm_weights ? backing.slot : -1;
        if (destination < 0) {
          for (int s = in.st->resident_slots; s < in.st->num_experts; ++s) {
            if (in.st->borrowed_slots[s - in.st->resident_slots].banks) continue;
            if (std::any_of(cands.begin(), cands.end(), [&](const PendingPromo& p) {
                  return p.st == in.st && p.destination_slot == s;
                })) continue;
            destination = s;
            break;
          }
        }
        if (destination < 0) continue;
        cands.push_back({in.st, in.index, out.index, out.st->slot_to_expert[out.index],
                         in.score - out.score, out.st, destination, backing});
        break;
      }
    }
  }

  // Worker: choose (cold expert, victim slot) pairs from the decode EMA and stage unpinned incoming experts into
  // promo_pinned_. Host residency tables are only read here; phase A/B mutate them on the launching thread.
  void SelectAndStagePromotions() noexcept {
    std::vector<MoEPackedOffloadState*> states;
    const onnxruntime::cuda::QMoESessionController* ctrl = nullptr;
    int dev_id = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      states = states_;
      ctrl = promo_ctrl_;
      dev_id = pending_dev_id_;
    }
    std::vector<PendingPromo> cands;
    auto finish = [&](bool ok) {
      std::lock_guard<std::mutex> lk(mu_);
      if (ok && !cands.empty()) {
        pending_ = std::move(cands);
        phase_ = PromoPhase::kStaged;
      } else {
        pending_.clear();
        phase_ = PromoPhase::kNone;
      }
    };
    if (!ctrl || cudaSetDevice(dev_id) != cudaSuccess) {
      finish(false);
      return;
    }
    // The limits of the session (ep.cuda.moe_packed_promo_max / ep.cuda.moe_packed_promo_per_layer); its nodes share
    // one configuration.
    int max_per_step = MoEPackedSessionSettings::kDefaultPromosPerStep;
    int max_per_layer = MoEPackedSessionSettings::kDefaultPromosPerLayer;
    const auto session_state = std::find_if(states.begin(), states.end(), [ctrl](const auto* st) {
      return st != nullptr && st->session_controller.get() == ctrl;
    });
    if (session_state != states.end()) {
      max_per_step = (*session_state)->promos_per_step;
      max_per_layer = (*session_state)->promos_per_layer;
    }
    if (max_per_step == 0 || max_per_layer == 0) {
      finish(false);
      return;
    }
    cands.reserve(64);
    if (max_per_step > 1 && std::any_of(states.begin(), states.end(), [ctrl](const auto* st) {
          return st->session_controller.get() == ctrl && st->d_borrowed_weights;
        })) {
      SelectCrossLayerPromotions(states, ctrl, max_per_step / 2, cands);
    }
    const size_t num_cross = cands.size();
    for (MoEPackedOffloadState* st : states) {
      if (!st || st->session_controller.get() != ctrl || !st->is_adaptive || st->live_resident_slots <= 16 ||
          st->shared_primary || !st->host_gate_up_scales.empty() || !st->host_down_scales.empty()) {
        continue;
      }
      if (!st->has_decode_misses.exchange(false, std::memory_order_relaxed)) {
        continue;
      }
      const std::lock_guard score_lock(st->decode_scores_mutex);
      const int32_t base_floor = std::max<int32_t>(16, (st->live_resident_slots * 3) / 8);
      const int32_t min_evict_slot = st->vmm_resident_buf ? std::max<int32_t>(st->core_slots, base_floor) : base_floor;
      if (min_evict_slot >= st->live_resident_slots) continue;
      const size_t first_of_layer = cands.size();
      const auto used_slot = [&](const PendingPromo& cand, int slot) {
        return &cand.VictimState() == st && cand.victim_slot == slot;
      };
      const auto used_expert = [&](const PendingPromo& cand, int e) { return cand.st == st && cand.cold_exp == e; };
      const auto already_selected = [&](const auto& matches, int index) {
        return std::any_of(cands.begin(), cands.begin() + num_cross, [&](const auto& p) { return matches(p, index); }) ||
               std::any_of(cands.begin() + first_of_layer, cands.end(), [&](const auto& p) { return matches(p, index); });
      };
      // Cold candidates in descending EMA order (ties keep the lower expert index first). A candidate that fits no
      // evictable slot (variable-rate CPTC capacity) is skipped so the remaining cold experts can still be promoted.
      std::vector<int> cold_order;
      for (int e = 0; e < st->num_experts; ++e) {
        if (st->host_expert_to_slot[static_cast<size_t>(e)] >= 0 || st->IsPeerResident(e)) continue;
        if (st->expert_ema[static_cast<size_t>(e)] > 1.8f && !already_selected(used_expert, e)) {
          cold_order.push_back(e);
        }
      }
      std::stable_sort(cold_order.begin(), cold_order.end(), [st](int a, int b) {
        return st->expert_ema[static_cast<size_t>(a)] > st->expert_ema[static_cast<size_t>(b)];
      });
      int picked = 0;
      for (const int best_cold : cold_order) {
        if (picked >= max_per_layer) break;
        const float best_cold_ema = st->expert_ema[static_cast<size_t>(best_cold)];

        int best_vs = -1;
        bool capacity_skipped = false;
        float lowest_ema = best_cold_ema * 0.72f - 0.6f;
        const int slot_limit = st->d_borrowed_weights ? st->num_experts : st->live_resident_slots;
        for (int vs = min_evict_slot; vs < slot_limit; ++vs) {
          if (vs >= st->live_resident_slots &&
              (vs < st->resident_slots || !st->borrowed_slots[vs - st->resident_slots].banks)) continue;
          const int v_exp = st->slot_to_expert[static_cast<size_t>(vs)];
          if (v_exp == MoEPackedOffloadState::kLentSlot) continue;
          if (!st->SlotFitsExpert(vs, best_cold)) {
            capacity_skipped = true;
            continue;
          }
          // An empty slot (left by a rolled-back promotion) is the cheapest victim.
          const float v_ema =
              (v_exp >= 0 && v_exp < st->num_experts) ? st->expert_ema[static_cast<size_t>(v_exp)] : -1.0f;
          if (v_ema < lowest_ema && !already_selected(used_slot, vs)) {
            lowest_ema = v_ema;
            best_vs = vs;
          }
        }
        if (best_vs < 0) {
          // Without capacity rejections, colder candidates have a lower eviction threshold and cannot find a victim.
          if (capacity_skipped) continue;
          break;
        }
        cands.push_back({st, best_cold, best_vs, st->slot_to_expert[static_cast<size_t>(best_vs)],
                         best_cold_ema - lowest_ema});
        ++picked;
      }
    }
    if (cands.empty() || max_per_step <= 0) {
      cands.clear();
      finish(false);
      return;
    }
    if (static_cast<int>(cands.size()) > max_per_step) {
      std::partial_sort(cands.begin(), cands.begin() + max_per_step, cands.end(),
                        [](const PendingPromo& a, const PendingPromo& b) { return a.gain > b.gain; });
      cands.resize(static_cast<size_t>(max_per_step));
    }

    size_t total_weight_bytes = 0;
    for (auto& it : cands) {
      if (!it.st->IsColdPinned(it.cold_exp)) {
        it.staged_off = static_cast<int64_t>(total_weight_bytes);
        total_weight_bytes += AlignUp256(it.st->ExpertTotalBytes(it.cold_exp));
      }
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!EnsureResourcesLocked(dev_id, total_weight_bytes).IsOK()) {
        cands.clear();
      }
    }
    for (const auto& it : cands) {
      if (it.staged_off < 0) continue;
      MoEPackedOffloadState* st = it.st;
      uint8_t* dst = promo_pinned_ + it.staged_off;
      const size_t gb = st->ExpertGateBytes(it.cold_exp);
      const size_t ub = st->ExpertUpBytes(it.cold_exp);
      const size_t db = st->ExpertDownBytes(it.cold_exp);
      std::memcpy(dst, st->ColdGatePtr(it.cold_exp), gb);
      std::memcpy(dst + gb, st->ColdUpPtr(it.cold_exp), ub);
      std::memcpy(dst + gb + ub, st->ColdDownPtr(it.cold_exp), db);
    }
    finish(true);
  }

  // Never launch on a partly published table. Retrying a Run cannot repair a partial CUDA copy.
  void MarkPendingTablesFailed() noexcept {
    for (const auto& it : pending_) {
      it.st->residency_publish_failed.store(true, std::memory_order_release);
      it.VictimState().residency_publish_failed.store(true, std::memory_order_release);
    }
  }

  // Uploads the residency tables of every state touched by pending_ on `stream` (synchronously when null).
  bool UploadPendingTablesLocked(cudaStream_t stream, bool publish_loans = false) noexcept {
    std::vector<MoEPackedOffloadState*> dirty;
    std::vector<MoEPackedOffloadState*> loan_tables;
    const auto add = [](auto& list, MoEPackedOffloadState* st) {
      if (std::find(list.begin(), list.end(), st) == list.end()) list.push_back(st);
    };
    for (const auto& it : pending_) {
      add(dirty, it.st);
      if (it.donor) {
        add(dirty, it.donor);
        if (publish_loans) {
          if (it.destination_slot >= it.st->resident_slots) add(loan_tables, it.st);
          if (it.victim_slot >= it.donor->resident_slots) add(loan_tables, it.donor);
        }
      }
    }
    size_t need = 0;
    for (const auto* st : dirty) {
      need += AlignUp256(st->host_expert_to_slot.size() * sizeof(int32_t));
      if (st->is_var_cptc) {
        need += AlignUp256(st->var_slot_gate_bits.size());
        need += AlignUp256(st->var_slot_down_bits.size());
      }
    }
    for (const auto* st : loan_tables) need += AlignUp256(st->borrowed_weights.size() * sizeof(MoEPackedSlotWeights));
    if (stream != nullptr && (tbl_pinned_ == nullptr || tbl_pinned_half_ < need)) {
      if (tbl_pinned_ != nullptr) {
        static_cast<void>(cudaStreamSynchronize(stream));
        static_cast<void>(cudaFreeHost(tbl_pinned_));
        tbl_pinned_ = nullptr;
        tbl_pinned_half_ = 0;
      }
      const size_t half = std::max<size_t>(need, size_t{1} << 20);
      if (cudaHostAlloc(reinterpret_cast<void**>(&tbl_pinned_), half * 2, cudaHostAllocDefault) == cudaSuccess) {
        tbl_pinned_half_ = half;
      } else {
        tbl_pinned_ = nullptr;
        static_cast<void>(cudaGetLastError());
        return false;
      }
    }
    uint8_t* base = (stream != nullptr) ? tbl_pinned_ + static_cast<size_t>(tbl_ring_idx_) * tbl_pinned_half_ : nullptr;
    tbl_ring_idx_ ^= 1;
    const auto upload = [&](void* dst, const void* src, size_t bytes) {
      if (stream == nullptr) return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
      std::memcpy(base, src, bytes);
      const auto rc = cudaMemcpyAsync(dst, base, bytes, cudaMemcpyHostToDevice, stream);
      base += AlignUp256(bytes);
      return rc == cudaSuccess;
    };
    for (const auto* st : loan_tables) {
      if (!upload(st->d_borrowed_weights.get(), st->borrowed_weights.data(),
                  st->borrowed_weights.size() * sizeof(MoEPackedSlotWeights))) return false;
    }
    for (const auto* st : dirty) {
      if (st->is_var_cptc && !st->var_slot_gate_bits.empty()) {
        if (!upload(st->d_slot_gate_bits.get(), st->var_slot_gate_bits.data(), st->var_slot_gate_bits.size())) {
          return false;
        }
        if (!upload(st->d_slot_down_bits.get(), st->var_slot_down_bits.data(), st->var_slot_down_bits.size())) {
          return false;
        }
      }
      if (!upload(st->d_expert_to_slot.get(), st->host_expert_to_slot.data(),
                  st->host_expert_to_slot.size() * sizeof(int32_t))) return false;
    }
    return true;
  }

  // Phase A: unmap the victims (the replay that follows treats them as cold, reading their mmap'd host copy) and
  // reserve the Host-VMM spare slots their weights will be swapped into.
  bool ApplyPhaseALocked(cudaStream_t stream) noexcept {
    std::vector<PendingPromo> valid;
    valid.reserve(pending_.size());
    for (auto it : pending_) {
      MoEPackedOffloadState* st = it.st;
      auto& donor = it.VictimState();
      if (it.victim_slot < 0 || static_cast<size_t>(it.victim_slot) >= donor.slot_to_expert.size()) continue;
      if (it.victim_slot >= donor.live_resident_slots && it.victim_slot < donor.resident_slots) continue;
      const auto backing = donor.BackingFor(it.victim_slot);
      if (!backing.weights.gate) continue;
      if (st->host_expert_to_slot[static_cast<size_t>(it.cold_exp)] >= 0) continue;
      const int old_exp = donor.slot_to_expert[static_cast<size_t>(it.victim_slot)];
      if (old_exp != it.old_exp || old_exp == MoEPackedOffloadState::kLentSlot) continue;
      const bool empty_slot = old_exp < 0;
      if (!empty_slot && (old_exp >= donor.num_experts ||
                          donor.host_expert_to_slot[static_cast<size_t>(old_exp)] != it.victim_slot)) {
        continue;
      }
      it.backing = backing;
      if (it.donor == nullptr) it.destination_slot = it.victim_slot;
      // A mapped-file incoming expert frees no pinned slot, so its victim must not consume the spare pool. Such a
      // victim, like one that finds no spare, takes the slot of a colder host expert in its layer instead.
      const bool incoming_pinned = static_cast<bool>(st->GetHostSlot(it.cold_exp));
      if (!empty_slot && donor.HasHostVmm() && !donor.GetHostSlot(old_exp)) {
        if (incoming_pinned) {
          it.spare_owner = st->share_host_spares ? FindHostSpare(donor) : &donor;
          if (it.spare_owner) it.eviction_host_slot = it.spare_owner->TakeHostSlot();
        }
        if (!it.eviction_host_slot) {
          // Skip this batch's incoming experts: the worker copies them from their slots after this phase.
          it.eviction_host_slot = donor.TakeColderHostSlot(old_exp, [&](int e) {
            return std::any_of(pending_.begin(), pending_.end(),
                               [&](const PendingPromo& p) { return p.st == &donor && p.cold_exp == e; });
          });
          it.spare_owner = it.eviction_host_slot ? &donor : nullptr;
        }
      }
      if (it.donor && !st->share_host_spares && !empty_slot && !donor.GetHostSlot(old_exp) &&
          !it.eviction_host_slot) continue;
      if (!empty_slot) {
        std::lock_guard<std::mutex> slk(donor.state_mu);
        donor.host_expert_to_slot[static_cast<size_t>(old_exp)] = -1;
      }
      if (!empty_slot && !it.eviction_host_slot) donor.WarmIfMapped(old_exp);
      const bool lends_native = it.donor && it.victim_slot < donor.resident_slots;
      donor.slot_to_expert[static_cast<size_t>(it.victim_slot)] =
          lends_native ? MoEPackedOffloadState::kLentSlot : -1;
      valid.push_back(it);
    }
    pending_ = std::move(valid);
    if (pending_.empty()) return false;
    return UploadPendingTablesLocked(stream) && cudaEventRecord(table_event_, stream) == cudaSuccess;
  }

  // Worker: the victim D2H swaps and incoming H2D copies, in order on the promotion stream behind phase A's table
  // upload. By default the copies are paced: 512 KiB chunks issued at most at the session's rate
  // (ep.cuda.moe_packed_promo_pace_gbps) and only while a replay is in flight and the CPU experts are idle, so that a
  // few chunks at most are moving when the next layer's experts start reading host DRAM, instead of a whole batch
  // competing with them. ORT_MOE_PACKED_PROMO_PACE=0 issues the batch at once.
  void IssuePromotionCopies() noexcept {
    std::vector<PendingPromo> items;
    int dev_id = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      items = pending_;
      dev_id = pending_dev_id_;
    }
    static const size_t chunk_bytes =
        static_cast<size_t>(EnvIntOrDefault("ORT_MOE_PACKED_PROMO_PACE_KB", 512, 64, 1 << 20)) << 10;
    static const int max_wait_us = EnvIntOrDefault("ORT_MOE_PACKED_PROMO_PACE_MAX_WAIT_US", 400, 0, 1000000);
    // A batch holds the promotions of one session, whose nodes share one configuration.
    const int pace_gbps =
        items.empty() ? MoEPackedSessionSettings::kDefaultPromoPaceGbps : std::max(items.front().st->promo_pace_gbps, 1);
    const bool paced = PacedCopies();
    bool ok = cudaSetDevice(dev_id) == cudaSuccess && cudaStreamWaitEvent(promo_stream_, table_event_, 0) == cudaSuccess;
    auto not_before = std::chrono::steady_clock::now();
    const auto copy = [&](uint8_t* dst, const uint8_t* src, size_t bytes, cudaMemcpyKind kind) {
      if (!paced) {
        ok = ok && cudaMemcpyAsync(dst, src, bytes, kind, promo_stream_) == cudaSuccess;
        return;
      }
      for (size_t off = 0; ok && off < bytes; off += chunk_bytes) {
        const size_t n = std::min(chunk_bytes, bytes - off);
        WaitForPromotionCopyWindow(not_before, max_wait_us);
        ok = cudaMemcpyAsync(dst + off, src + off, n, kind, promo_stream_) == cudaSuccess;
        // 1 GB/s moves one byte per nanosecond.
        not_before = std::chrono::steady_clock::now() + std::chrono::nanoseconds(n / static_cast<size_t>(pace_gbps));
      }
    };
    for (const auto& it : items) {
      MoEPackedOffloadState* st = it.st;
      auto& donor = it.VictimState();
      const auto& gpu = it.backing.weights;
      if (const auto slot = it.eviction_host_slot) {
        const size_t ev_gb = (it.old_exp >= 0) ? donor.ExpertGateBytes(it.old_exp) : donor.gate_exp_bytes;
        const size_t ev_ub = (it.old_exp >= 0) ? donor.ExpertUpBytes(it.old_exp) : donor.up_exp_bytes;
        const size_t ev_db = (it.old_exp >= 0) ? donor.ExpertDownBytes(it.old_exp) : donor.down_exp_bytes;
        copy(slot.gate, gpu.gate, ev_gb, cudaMemcpyDeviceToHost);
        copy(slot.up, gpu.up, ev_ub, cudaMemcpyDeviceToHost);
        copy(slot.down, gpu.down, ev_db, cudaMemcpyDeviceToHost);
      }
      const size_t gb = st->ExpertGateBytes(it.cold_exp);
      const size_t ub = st->ExpertUpBytes(it.cold_exp);
      const size_t db = st->ExpertDownBytes(it.cold_exp);
      const uint8_t* src_gate = it.staged_off >= 0 ? promo_pinned_ + it.staged_off : st->ColdGatePtr(it.cold_exp);
      const uint8_t* src_up = it.staged_off >= 0 ? promo_pinned_ + it.staged_off + gb : st->ColdUpPtr(it.cold_exp);
      const uint8_t* src_down = it.staged_off >= 0 ? promo_pinned_ + it.staged_off + gb + ub
                                                   : st->ColdDownPtr(it.cold_exp);
      copy(const_cast<uint8_t*>(gpu.gate), src_gate, gb, cudaMemcpyHostToDevice);
      copy(const_cast<uint8_t*>(gpu.up), src_up, ub, cudaMemcpyHostToDevice);
      copy(const_cast<uint8_t*>(gpu.down), src_down, db, cudaMemcpyHostToDevice);
    }
    ok = ok && cudaEventRecord(promo_done_event_, promo_stream_) == cudaSuccess;
    if (!ok) {
      static_cast<void>(cudaGetLastError());
      static_cast<void>(cudaStreamSynchronize(promo_stream_));
    }
    std::lock_guard<std::mutex> lk(mu_);
    phase_ = ok ? PromoPhase::kIssued : PromoPhase::kFailed;
  }

  // A promotion whose copies were not (all) issued: the victim slots stay unmapped (their weights may be partly
  // overwritten; selection refills empty slots first), the victims stay cold on their original host copy, and the
  // reserved Host-VMM slots return to the free list. A colder expert whose slot was taken stays file-backed.
  void RollbackPendingLocked() noexcept {
    for (const auto& it : pending_) {
      auto& donor = it.VictimState();
      if (it.eviction_host_slot) it.spare_owner->free_host_slots.push_back(it.eviction_host_slot);
      if (it.donor) donor.slot_to_expert[it.victim_slot] = -1;
    }
    pending_.clear();
    phase_ = PromoPhase::kNone;
  }

  bool VerifyPromotionCopiesLocked() {
    static const bool enabled = GetEnvironmentVar("ORT_MOE_PACKED_VERIFY_SLOT_COPIES") == "1";
    if (!enabled) return true;
    for (const auto& it : pending_) {
      const auto& in = *it.st;
      const auto& out = it.VictimState();
      const auto& dev = it.backing.weights;
      const size_t ce = static_cast<size_t>(it.cold_exp);
      const auto same = [&](const uint8_t* actual, const uint8_t* expected, size_t bytes) {
        for (size_t off = 0; off < bytes;) {
          const size_t len = std::min(promo_pinned_cap_, bytes - off);
          if (cudaMemcpy(promo_pinned_, actual + off, len, cudaMemcpyDeviceToHost) != cudaSuccess ||
              std::memcmp(promo_pinned_, expected + off, len) != 0) {
            return false;
          }
          off += len;
        }
        return true;
      };
      const auto src_g = in.is_var_cptc ? (in.host_gate_w + in.var_host_gate_off[ce]) : (in.host_gate_w + ce * in.gate_exp_bytes);
      const auto src_u = in.is_var_cptc ? (in.host_up_w + in.var_host_up_off[ce]) : (in.host_up_w + ce * in.up_exp_bytes);
      const auto src_d = in.is_var_cptc ? (in.host_down_w + in.var_host_down_off[ce]) : (in.host_down_w + ce * in.down_exp_bytes);
      bool ok = same(dev.gate, src_g, in.ExpertGateBytes(it.cold_exp)) &&
                same(dev.up, src_u, in.ExpertUpBytes(it.cold_exp)) &&
                same(dev.down, src_d, in.ExpertDownBytes(it.cold_exp));
      if (const auto slot = it.eviction_host_slot) {
        const size_t e = static_cast<size_t>(it.old_exp);
        const auto ev_g = out.is_var_cptc ? (out.host_gate_w + out.var_host_gate_off[e]) : (out.host_gate_w + e * out.gate_exp_bytes);
        const auto ev_u = out.is_var_cptc ? (out.host_up_w + out.var_host_up_off[e]) : (out.host_up_w + e * out.up_exp_bytes);
        const auto ev_d = out.is_var_cptc ? (out.host_down_w + out.var_host_down_off[e]) : (out.host_down_w + e * out.down_exp_bytes);
        ok = ok && std::memcmp(slot.gate, ev_g, out.ExpertGateBytes(it.old_exp)) == 0 &&
             std::memcmp(slot.up, ev_u, out.ExpertUpBytes(it.old_exp)) == 0 &&
             std::memcmp(slot.down, ev_d, out.ExpertDownBytes(it.old_exp)) == 0;
      }
      if (!ok) {
        std::fprintf(stderr, "QMoEOffload expert bytes differ after promotion: layer=%d expert=%d victim_layer=%d slot=%d\n",
                     in.layer_index, it.cold_exp, out.layer_index, it.victim_slot);
        return false;
      }
      ++verified_items_;
    }
    return true;
  }

  // Phase B: the copies landed; map the incoming experts and settle the Host-VMM swap bookkeeping.
  bool ApplyPhaseBLocked(cudaStream_t stream) noexcept {
    // Only compare file-backed initializers from a live run, not from a teardown drain.
    if (stream && !VerifyPromotionCopiesLocked()) {
      MarkPendingTablesFailed();
      RollbackPendingLocked();
      return false;
    }
    for (const auto& it : pending_) {
      MoEPackedOffloadState* st = it.st;
      auto& donor = it.VictimState();
      if (it.eviction_host_slot) {
        donor.host_slots[it.old_exp] = it.eviction_host_slot;
        if (it.spare_owner != &donor) ++shared_spare_items_;
      } else if (st->share_host_spares && it.old_exp >= 0 && !donor.GetHostSlot(it.old_exp)) {
        ++mapped_swap_items_;
      }
      // A pinned incoming weight becomes a spare even if the victim had to stay
      // file-backed. Decode can recover its free pool after a large KV expansion.
      if ((it.eviction_host_slot || st->share_host_spares) && st->GetHostSlot(it.cold_exp)) {
        auto& spare_pool = st->share_host_spares && it.spare_owner ? *it.spare_owner : *st;
        spare_pool.free_host_slots.push_back(std::exchange(st->host_slots[it.cold_exp], {}));
      }
      if (it.donor) {
        if (it.victim_slot >= donor.resident_slots) donor.SetBorrowedSlot(it.victim_slot, {});
        if (it.destination_slot >= st->resident_slots) st->SetBorrowedSlot(it.destination_slot, it.backing);
        ++cross_layer_items_;
      }
      {
        std::lock_guard<std::mutex> slk(st->state_mu);
        st->host_expert_to_slot[static_cast<size_t>(it.cold_exp)] = it.destination_slot;
      }
      st->slot_to_expert[static_cast<size_t>(it.destination_slot)] = it.cold_exp;
      if (st->is_var_cptc) {
        st->var_slot_gate_bits[static_cast<size_t>(it.destination_slot)] =
            st->var_expert_gate_bits[static_cast<size_t>(it.cold_exp)];
        st->var_slot_down_bits[static_cast<size_t>(it.destination_slot)] =
            st->var_expert_down_bits[static_cast<size_t>(it.cold_exp)];
      }
      st->total_promotions.fetch_add(1, std::memory_order_relaxed);
    }
    ++mapped_batches_;
    mapped_items_ += pending_.size();
    const bool ok = UploadPendingTablesLocked(stream, true);
    if (!ok) MarkPendingTablesFailed();
    pending_.clear();
    phase_ = PromoPhase::kNone;
    return ok;
  }

  // Completes or discards in-flight promotion work so host residency tables are final. Caller holds `lk` on mu_.
  bool DrainLocked(std::unique_lock<std::mutex>& lk) noexcept {
    pace_bypass_.store(true, std::memory_order_release);
    promo_done_cv_.wait(lk, [this] { return !promo_worker_busy_; });
    pace_bypass_.store(false, std::memory_order_release);
    if (phase_ == PromoPhase::kStaged || phase_ == PromoPhase::kSelecting) {
      pending_.clear();
    } else if (phase_ == PromoPhase::kFailed) {
      RollbackPendingLocked();
    } else if (phase_ == PromoPhase::kIssued) {
      int prev_dev = 0;
      const bool switch_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != promo_device_id_);
      if (switch_dev) static_cast<void>(cudaSetDevice(promo_device_id_));
      const bool copies_ready = cudaStreamSynchronize(promo_stream_) == cudaSuccess &&
                                cudaDeviceSynchronize() == cudaSuccess;
      if (!copies_ready) {
        MarkPendingTablesFailed();
        RollbackPendingLocked();
      }
      const bool ok = copies_ready && ApplyPhaseBLocked(nullptr);
      if (!ok) {
        std::fprintf(stderr, "QMoEOffload failed to publish expert slots while draining promotions\n");
      }
      if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
      return ok;
    }
    phase_ = PromoPhase::kNone;
    return true;
  }

 public:
  static bool QueryDeviceWideFreeVram([[maybe_unused]] int device_id, size_t* out_free) noexcept {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
#if defined(_WIN32)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
      struct NvmlMemInfo {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
      };
      struct NvmlDyn {
        using FnInit = int (*)();
        using FnByUuid = int (*)(const char*, void**);
        using FnMem = int (*)(void*, NvmlMemInfo*);
        FnByUuid by_uuid{nullptr};
        FnMem mem{nullptr};
        bool ok{false};
      };
      static const NvmlDyn nvml = []() {
        NvmlDyn n{};
        // The display driver installs NVML in System32; never search the application or current directory.
        HMODULE mod = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!mod) return n;
        auto init_fn = reinterpret_cast<NvmlDyn::FnInit>(GetProcAddress(mod, "nvmlInit_v2"));
        if (!init_fn) init_fn = reinterpret_cast<NvmlDyn::FnInit>(GetProcAddress(mod, "nvmlInit"));
        n.by_uuid = reinterpret_cast<NvmlDyn::FnByUuid>(GetProcAddress(mod, "nvmlDeviceGetHandleByUUID"));
        n.mem = reinterpret_cast<NvmlDyn::FnMem>(GetProcAddress(mod, "nvmlDeviceGetMemoryInfo"));
        n.ok = init_fn && n.by_uuid && n.mem && (init_fn() == 0);
        return n;
      }();
      if (nvml.ok) {
        const auto* u = reinterpret_cast<const uint8_t*>(prop.uuid.bytes);
        char uuid_str[64]{};
        std::snprintf(uuid_str, sizeof(uuid_str),
                      "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                      u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
                      u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        void* nvml_dev = nullptr;
        NvmlMemInfo m{};
        if (nvml.by_uuid(uuid_str, &nvml_dev) == 0 && nvml_dev && nvml.mem(nvml_dev, &m) == 0 && m.total > 0) {
          free_b = std::min<size_t>(free_b, static_cast<size_t>(m.free));
        }
      }
    }
#endif
    *out_free = free_b;
    return true;
  }

  // Unmaps trailing VMM expert slots across layers on `device_id` until at least `min_free_bytes` of physical VRAM
  // is available for elastic KV expansion. Safe across captured CUDA graphs because d_expert_to_slot is updated first.
  bool Drain() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    return DrainLocked(lk);
  }

  bool EnsureFreeVram(int device_id, uint64_t min_free_bytes) noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    if (!DrainLocked(lk)) return false;
    int prev_dev = 0;
    const bool switch_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id);
    if (switch_dev && cudaSetDevice(device_id) != cudaSuccess) return false;

    size_t free_b = 0;
    if (cudaDeviceSynchronize() != cudaSuccess || !QueryDeviceWideFreeVram(device_id, &free_b)) {
      if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
      return false;
    }
    if (free_b >= min_free_bytes) {
      if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
      return true;
    }

    std::vector<MoEPackedOffloadState*> dev_states;
    for (MoEPackedOffloadState* st : states_) {
      if (st && st->device_id == device_id && st->vmm_weights && st->live_resident_slots > 8) {
        dev_states.push_back(st);
      }
    }
    if (dev_states.empty()) {
      if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
      return false;
    }

    const bool rank_tails = std::any_of(dev_states.begin(), dev_states.end(),
                                        [](const auto* st) { return st->share_host_spares; });
    // Preserve the historical round-robin path unless shared slots are requested.
    size_t cursor = dev_states.size();
    while (free_b < min_free_bytes) {
      struct Tail {
        MoEPackedOffloadState* st;
        int32_t keep;
        size_t bytes;
        float cost;
      };
      std::vector<Tail> ranked;
      if (rank_tails) {
        for (auto* st : dev_states) {
          const std::lock_guard score_lock(st->decode_scores_mutex);
          const int32_t floor = std::max<int32_t>(8, st->resident_slots / 2);
          const auto& bank = *st->vmm_weights;
          float cost = 0.f;
          for (int32_t keep = st->live_resident_slots - 1; keep >= floor; --keep) {
            const int e = st->slot_to_expert[keep];
            if (e >= 0) cost += 0.25f + st->expert_ema[e];
            const size_t bytes = bank.gate.ReclaimableBytes(keep * st->gate_exp_bytes) +
                                 bank.up.ReclaimableBytes(keep * st->up_exp_bytes) +
                                 bank.down.ReclaimableBytes(keep * st->down_exp_bytes);
            if (bytes != 0) {
              ranked.push_back({st, keep, bytes,
                                cost * (1.f + 0.25f * st->exposed_misses_ema) / static_cast<float>(bytes)});
              break;
            }
          }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.cost < b.cost; });
      }
      std::vector<MoEPackedOffloadState*> batch;
      batch.reserve(4);
      size_t selected_bytes = 0;
      for (size_t i = 0; i < (rank_tails ? ranked.size() : dev_states.size()) && batch.size() < 4; ++i) {
        if (!rank_tails) cursor = (cursor == 0) ? (dev_states.size() - 1) : (cursor - 1);
        MoEPackedOffloadState* st = rank_tails ? ranked[i].st : dev_states[cursor];
        const int32_t min_keep = std::max<int32_t>(8, st->resident_slots / 2);
        if (st->live_resident_slots <= min_keep) continue;
        const int32_t step = std::max<int32_t>(4, (st->resident_slots + 15) / 16);
        const int32_t new_slots = rank_tails ? ranked[i].keep : std::max<int32_t>(min_keep, st->live_resident_slots - step);
        for (int32_t s = new_slots; s < st->live_resident_slots; ++s) {
          const int32_t exp = st->slot_to_expert[static_cast<size_t>(s)];
          if (exp >= 0) {
            if (st->reclaimed_slot_experts.size() < static_cast<size_t>(st->resident_slots)) {
              st->reclaimed_slot_experts.resize(static_cast<size_t>(st->resident_slots), -1);
            }
            st->reclaimed_slot_experts[static_cast<size_t>(s)] = exp;
          }
          if (exp >= 0 && exp < st->num_experts && st->host_expert_to_slot[static_cast<size_t>(exp)] == s) {
            if (st->HasHostVmm() && !st->GetHostSlot(exp)) {
              // KV growth retires GPU slots without returning incoming host slots. Preserve five of the original
              // six pinned spares per layer for the steady-state swaps; beyond them, take a colder expert's slot.
              auto* pool = st->share_host_spares ? FindHostSpare(*st, /*reserve=*/5) : st;
              auto slot = pool ? pool->TakeHostSlot() : MoEPackedOffloadState::HostSlot{};
              if (!slot) {
                pool = st;
                slot = st->TakeColderHostSlot(exp, [](int) { return false; });
              }
              if (slot) {
                // The cudaDeviceSynchronize below completes these copies before the bank shrinks.
                const auto gpu = st->NativeWeights(s);
                if (cudaMemcpyAsync(slot.gate, gpu.gate, st->gate_exp_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpyAsync(slot.up, gpu.up, st->up_exp_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpyAsync(slot.down, gpu.down, st->down_exp_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                  st->host_slots[static_cast<size_t>(exp)] = slot;
                } else {
                  static_cast<void>(cudaGetLastError());
                  pool->free_host_slots.push_back(slot);
                  std::fprintf(stderr, "QMoEOffload failed to copy elastic victim %d:%d; using its original weights\n",
                               st->layer_index, exp);
                }
              }
            }
            {
              std::lock_guard<std::mutex> slk(st->state_mu);
              st->host_expert_to_slot[static_cast<size_t>(exp)] = -1;
              st->residency_evict_gen.fetch_add(1, std::memory_order_release);
            }
            st->WarmIfMapped(exp);
          }
          st->slot_to_expert[static_cast<size_t>(s)] = -1;
        }
        st->live_resident_slots = new_slots;
        batch.push_back(st);
        if (rank_tails) {
          selected_bytes += ranked[i].bytes;
          if (selected_bytes >= min_free_bytes - free_b) break;
        }
      }
      if (batch.empty()) break;

      bool copied = true;
      for (MoEPackedOffloadState* st : batch) {
        const auto rc = cudaMemcpy(st->d_expert_to_slot.get(), st->host_expert_to_slot.data(),
                                   static_cast<size_t>(st->num_experts) * sizeof(int32_t), cudaMemcpyHostToDevice);
        copied = copied && rc == cudaSuccess;
      }
      if (!copied || cudaDeviceSynchronize() != cudaSuccess) {
        for (auto* st : batch) st->residency_publish_failed.store(true, std::memory_order_release);
        std::fprintf(stderr, "QMoEOffload could not publish resident slots before elastic VMM reclaim\n");
        if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
        return false;
      }

      for (MoEPackedOffloadState* st : batch) {
        st->active_physical_slots = st->live_resident_slots;
        const size_t n_live = static_cast<size_t>(st->live_resident_slots);
        st->vmm_weights->gate.ShrinkToUsedBytes(n_live * st->gate_exp_bytes);
        st->vmm_weights->up.ShrinkToUsedBytes(n_live * st->up_exp_bytes);
        st->vmm_weights->down.ShrinkToUsedBytes(n_live * st->down_exp_bytes);
      }
      if (!QueryDeviceWideFreeVram(device_id, &free_b)) break;
    }

    if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
    return free_b >= min_free_bytes;
  }

  // Re-maps previously unmapped tail VMM spans when physical VRAM headroom exceeds `keep_free_bytes` and restores
  // each slot's previous expert assignment.
  int RestoreFreeVram(int device_id, uint64_t keep_free_bytes) noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    int prev_dev = 0;
    const bool switch_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id);
    if (switch_dev && cudaSetDevice(device_id) != cudaSuccess) return 0;

    bool any_shrunk_state = false;
    for (MoEPackedOffloadState* st : states_) {
      if (st && st->device_id == device_id && st->vmm_weights &&
          st->live_resident_slots < st->resident_slots) {
        any_shrunk_state = true;
        break;
      }
    }
    if (!any_shrunk_state || !DrainLocked(lk)) {
      if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
      return 0;
    }

    size_t free_b = 0;
    if (!QueryDeviceWideFreeVram(device_id, &free_b) || free_b <= keep_free_bytes + (64ULL << 20)) {
      if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
      return 0;
    }

    int total_restored = 0;
    bool progress = true;
    while (progress && free_b > keep_free_bytes + (64ULL << 20)) {
      progress = false;
      for (MoEPackedOffloadState* st : states_) {
        if (!st || st->device_id != device_id || !st->vmm_weights ||
            st->live_resident_slots >= st->resident_slots) {
          continue;
        }
        const int32_t step = std::max<int32_t>(4, (st->resident_slots + 15) / 16);
        const int32_t want_slots = std::min<int32_t>(st->resident_slots, st->live_resident_slots + step);
        const size_t add_bytes = static_cast<size_t>(want_slots - st->live_resident_slots) * st->slot_bytes + (6ULL << 20);
        if (free_b <= keep_free_bytes + add_bytes) continue;

        auto& banks = *st->vmm_weights;
        const size_t prev_gate_b = banks.gate.MappedBytes();
        const size_t prev_up_b = banks.up.MappedBytes();
        const size_t prev_down_b = banks.down.MappedBytes();
        if (!banks.gate.GrowToBytes(static_cast<size_t>(want_slots) * st->gate_exp_bytes) ||
            !banks.up.GrowToBytes(static_cast<size_t>(want_slots) * st->up_exp_bytes) ||
            !banks.down.GrowToBytes(static_cast<size_t>(want_slots) * st->down_exp_bytes)) {
          banks.gate.ShrinkToUsedBytes(prev_gate_b);
          banks.up.ShrinkToUsedBytes(prev_up_b);
          banks.down.ShrinkToUsedBytes(prev_down_b);
          break;
        }
        const int32_t safe_slots = static_cast<int32_t>(std::min<size_t>({static_cast<size_t>(st->resident_slots),
                                                                          banks.gate.MappedBytes() / st->gate_exp_bytes,
                                                                          banks.up.MappedBytes() / st->up_exp_bytes,
                                                                          banks.down.MappedBytes() / st->down_exp_bytes}));
        if (safe_slots <= st->live_resident_slots) continue;

        bool copy_failed = false;
        for (int32_t s = st->live_resident_slots; s < safe_slots; ++s) {
          if (static_cast<size_t>(s) >= st->reclaimed_slot_experts.size()) continue;
          const int best_e = st->reclaimed_slot_experts[static_cast<size_t>(s)];
          if (best_e < 0 || best_e >= st->num_experts) continue;
          if (st->host_expert_to_slot[static_cast<size_t>(best_e)] >= 0 || st->IsPeerResident(best_e) ||
              (!st->is_evictable_host_expert.empty() &&
               st->is_evictable_host_expert[static_cast<size_t>(best_e)] != 0)) {
            st->reclaimed_slot_experts[static_cast<size_t>(s)] = -1;
            continue;
          }
          // A slot holds the expert only once all of its weights arrived; the slots restored before it stay valid.
          if (cudaMemcpy(st->gpu_gate_bank + static_cast<size_t>(s) * st->gate_exp_bytes, st->ColdGatePtr(best_e),
                         st->gate_exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
              cudaMemcpy(st->gpu_up_bank + static_cast<size_t>(s) * st->up_exp_bytes, st->ColdUpPtr(best_e),
                         st->up_exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
              cudaMemcpy(st->gpu_down_bank + static_cast<size_t>(s) * st->down_exp_bytes, st->ColdDownPtr(best_e),
                         st->down_exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            copy_failed = true;
            break;
          }
          if ((st->d_res_gate_up_scales &&
               cudaMemcpy(st->d_res_gate_up_scales.get() + s,
                          &st->host_gate_up_scales[static_cast<size_t>(best_e)], sizeof(float),
                          cudaMemcpyHostToDevice) != cudaSuccess) ||
              (st->d_res_down_scales &&
               cudaMemcpy(st->d_res_down_scales.get() + s,
                          &st->host_down_scales[static_cast<size_t>(best_e)], sizeof(float),
                          cudaMemcpyHostToDevice) != cudaSuccess)) {
            static_cast<void>(cudaGetLastError());
            copy_failed = true;
            break;
          }
          if (st->GetHostSlot(best_e)) {
            st->free_host_slots.push_back(std::exchange(st->host_slots[static_cast<size_t>(best_e)], {}));
          }
          st->slot_to_expert[static_cast<size_t>(s)] = best_e;
          st->reclaimed_slot_experts[static_cast<size_t>(s)] = -1;
          {
            std::lock_guard<std::mutex> slk(st->state_mu);
            st->host_expert_to_slot[static_cast<size_t>(best_e)] = s;
          }
          st->live_resident_slots = s + 1;
          st->active_physical_slots = st->live_resident_slots;
          ++total_restored;
          progress = true;
        }
        // Until the table reaches the device, the restored experts stay cold there and run from their host weights.
        if (cudaMemcpy(st->d_expert_to_slot.get(), st->host_expert_to_slot.data(),
                       static_cast<size_t>(st->num_experts) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          copy_failed = true;
        }
        if (copy_failed || !QueryDeviceWideFreeVram(device_id, &free_b) || free_b <= keep_free_bytes + (64ULL << 20)) {
          progress = false;
          break;
        }
      }
    }
    static_cast<void>(cudaDeviceSynchronize());
    if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
    return total_restored;
  }

 private:
  Status EnsureResourcesLocked(int device_id, size_t min_pinned_bytes) {
    if (promo_stream_ != nullptr && promo_device_id_ != device_id) {
      ReleaseResourcesLocked();
    }
    promo_device_id_ = device_id;
    if (promo_stream_ == nullptr) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamCreateWithFlags(&promo_stream_, cudaStreamNonBlocking)));
    }
    if (promo_done_event_ == nullptr) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&promo_done_event_, cudaEventDisableTiming)));
    }
    if (table_event_ == nullptr) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventCreateWithFlags(&table_event_, cudaEventDisableTiming)));
    }
    if (promo_pinned_cap_ < min_pinned_bytes) {
      if (promo_pinned_ != nullptr) {
        static_cast<void>(cudaFreeHost(promo_pinned_));
        promo_pinned_ = nullptr;
        promo_pinned_cap_ = 0;
      }
      const size_t alloc_sz = std::max<size_t>(min_pinned_bytes, size_t{64} << 20);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaHostAlloc(reinterpret_cast<void**>(&promo_pinned_), alloc_sz, cudaHostAllocDefault)));
      promo_pinned_cap_ = alloc_sz;
    }
    return Status::OK();
  }

  void ReleaseResourcesLocked() noexcept {
    if (promo_device_id_ >= 0 && (promo_stream_ != nullptr || promo_done_event_ != nullptr || promo_pinned_ != nullptr)) {
      int prev_dev = 0;
      const bool switch_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != promo_device_id_);
      if (switch_dev) static_cast<void>(cudaSetDevice(promo_device_id_));
      if (promo_stream_) {
        static_cast<void>(cudaStreamSynchronize(promo_stream_));
        static_cast<void>(cudaStreamDestroy(promo_stream_));
        promo_stream_ = nullptr;
      }
      if (promo_done_event_) {
        static_cast<void>(cudaEventDestroy(promo_done_event_));
        promo_done_event_ = nullptr;
      }
      if (table_event_) {
        static_cast<void>(cudaEventDestroy(table_event_));
        table_event_ = nullptr;
      }
      if (promo_pinned_) {
        static_cast<void>(cudaFreeHost(promo_pinned_));
        promo_pinned_ = nullptr;
        promo_pinned_cap_ = 0;
      }
      if (tbl_pinned_) {
        static_cast<void>(cudaFreeHost(tbl_pinned_));
        tbl_pinned_ = nullptr;
        tbl_pinned_half_ = 0;
      }
      if (switch_dev) static_cast<void>(cudaSetDevice(prev_dev));
    }
    pending_.clear();
    phase_ = PromoPhase::kNone;
    promo_ctrl_ = nullptr;
    promo_owner_replays_in_flight_.store(0, std::memory_order_release);
    promo_device_id_ = -1;
  }

  std::mutex mu_;
  std::condition_variable promo_cv_;
  std::condition_variable promo_done_cv_;
  std::thread promo_worker_;
  bool promo_stop_{false};
  bool promo_worker_busy_{false};
  // Counts in-flight decode replays belonging to `promo_ctrl_`; read by the copy pacer without mu_.
  std::atomic<int> promo_owner_replays_in_flight_{0};
  // Set while a drain waits for the worker, so that paced copies are issued without waiting for a copy window.
  std::atomic<bool> pace_bypass_{false};
  PromoJob job_{PromoJob::kSelect};
  PromoPhase phase_{PromoPhase::kNone};
  std::vector<PendingPromo> pending_;
  int pending_dev_id_{-1};
  std::vector<MoEPackedOffloadState*> states_;
  int promo_device_id_{-1};
  cudaStream_t promo_stream_{nullptr};
  uint64_t mapped_batches_{0};
  uint64_t mapped_items_{0};
  uint64_t cross_layer_items_{0};
  uint64_t shared_spare_items_{0};
  uint64_t mapped_swap_items_{0};
  uint64_t verified_items_{0};
  uint64_t late_replays_{0};
  std::atomic<uint64_t> select_us_{0};
  std::atomic<uint64_t> issue_us_{0};
  uint64_t late_run_id_{0};
  cudaEvent_t promo_done_event_{nullptr};
  cudaEvent_t table_event_{nullptr};
  uint8_t* promo_pinned_{nullptr};
  size_t promo_pinned_cap_{0};
  uint8_t* tbl_pinned_{nullptr};
  size_t tbl_pinned_half_{0};
  int tbl_ring_idx_{0};
  const onnxruntime::cuda::QMoESessionController* promo_ctrl_{nullptr};
  const onnxruntime::cuda::QMoESessionController* last_ctrl_{nullptr};
  uint64_t last_run_id_{0};
};

// ORT_MOE_PACKED_MIN_FREE_VRAM_MB (default 0): device-wide free VRAM that OrtCudaMoEPackedEnsureFreeVram keeps at least
// and OrtCudaMoEPackedRestoreVram leaves. Under the Windows WDDM driver cudaMemGetInfo reports the process's OS
// video-memory budget minus its usage; a process near or over its budget can have allocations moved to system memory
// when other processes need VRAM, and the kernels that read them then run several times slower. GenAI calls
// EnsureFreeVram last before the first long prompt's prefill, so a floor of that request plus 1-2 GiB keeps the decode
// inside the budget on a shared desktop, at the cost of fewer resident experts.
uint64_t MoEPackedMinFreeVramBytes() {
  static const uint64_t bytes =
      static_cast<uint64_t>(std::max(0, ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_MIN_FREE_VRAM_MB", 0)))
      << 20;
  return bytes;
}

}  // namespace

void ShutdownMoEPackedBackgroundServices() noexcept {
  if (MoEPackedDoorbellService::Instance().ShutdownIfIdle()) {
    MoEPackedPrefillCpuSplitRunner::ForEachDevice([](MoEPackedPrefillCpuSplitRunner& runner) { runner.Shutdown(); });
  }
}

#if defined(_WIN32)
#define ORT_MOE_PACKED_EXPORT extern "C" __declspec(dllexport)
#else
#define ORT_MOE_PACKED_EXPORT extern "C" __attribute__((visibility("default")))
#endif

ORT_MOE_PACKED_EXPORT int OrtCudaMoEPackedEnsureFreeVram(int device_id, uint64_t min_free_bytes) {
  return MoEPackedDecodePromoManager::Instance().EnsureFreeVram(device_id,
                                                                std::max(min_free_bytes, MoEPackedMinFreeVramBytes()))
             ? 1
             : 0;
}

ORT_MOE_PACKED_EXPORT int OrtCudaMoEPackedRestoreVram(int device_id, uint64_t keep_free_bytes) {
  return MoEPackedDecodePromoManager::Instance().RestoreFreeVram(device_id,
                                                                 std::max(keep_free_bytes, MoEPackedMinFreeVramBytes()));
}

namespace {
class SharedMoEPackedPrimaryRegistry {
 public:
  static void Register(const onnxruntime::cuda::QMoESessionController* ctrl, int32_t layer_idx,
                       const std::shared_ptr<MoEPackedOffloadState>& state) {
    if (!ctrl || !state) return;
    std::lock_guard<std::mutex> lk(Mutex());
    Map()[{ctrl, layer_idx}] = state;
  }

  static std::shared_ptr<MoEPackedOffloadState> Find(
      const onnxruntime::cuda::QMoESessionController* ctrl, int32_t layer_idx) {
    if (!ctrl) return nullptr;
    std::lock_guard<std::mutex> lk(Mutex());
    auto it = Map().find({ctrl, layer_idx});
    return it != Map().end() ? it->second.lock() : nullptr;
  }

  static void Unregister(const onnxruntime::cuda::QMoESessionController* ctrl, int32_t layer_idx) noexcept {
    if (!ctrl) return;
    std::lock_guard<std::mutex> lk(Mutex());
    Map().erase({ctrl, layer_idx});
  }

 private:
  using Key = std::pair<const onnxruntime::cuda::QMoESessionController*, int32_t>;
  static std::mutex& Mutex() {
    static std::mutex m;
    return m;
  }
  static std::map<Key, std::weak_ptr<MoEPackedOffloadState>>& Map() {
    static std::map<Key, std::weak_ptr<MoEPackedOffloadState>> mp;
    return mp;
  }
};
}  // namespace

size_t MoEPackedOffloadState::CurrentElasticEvictedBytes() const noexcept {
  if (shared_primary || !vmm_resident_buf) return 0;
  std::lock_guard<std::mutex> lk(state_mu);
  return vmm_resident_buf->EvictedBytes();
}

Status MoEPackedOffloadState::TryEvictElasticBytes(size_t min_bytes_to_free, size_t& out_freed) noexcept {
  out_freed = 0;
  try {
    if (shared_primary || !vmm_resident_buf || min_bytes_to_free == 0 || !d_expert_to_slot) {
      return Status::OK();
    }
    std::unique_lock<std::shared_mutex> evict_lk(evict_mu);
    {
      std::lock_guard<std::mutex> lk(state_mu);
      if (vmm_resident_buf->ChooseTargetSlotsForFreeBytes(min_bytes_to_free) >= active_physical_slots) {
        return Status::OK();
      }
    }
    static_cast<void>(MoEPackedDecodePromoManager::Instance().Drain());
    MoEPackedDoorbellService::Instance().WaitUntilDoorbellIdle();

    int prev_dev = -1;
    const bool have_prev = (device_id >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess);
    const bool restore_dev = have_prev && prev_dev != device_id;
    if (device_id >= 0 && (!have_prev || prev_dev != device_id)) {
      cudaError_t dev_err = cudaSetDevice(device_id);
      if (dev_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked cudaSetDevice failed: ", cudaGetErrorString(dev_err));
      }
    }
    auto restore_guard = gsl::finally([prev_dev, restore_dev]() {
      if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    });
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked device sync failed before elastic eviction: ", cudaGetErrorString(sync_err));
    }

    std::lock_guard<std::mutex> lk(state_mu);
    const int32_t target_phys =
        std::max<int32_t>(core_slots, vmm_resident_buf->ChooseTargetSlotsForFreeBytes(min_bytes_to_free));
    if (target_phys >= active_physical_slots) return Status::OK();

    std::vector<int32_t> next_slot_to_expert = slot_to_expert;
    std::vector<int32_t> next_host_expert_to_slot = host_expert_to_slot;
    std::vector<int32_t> next_reclaimed_slot_experts = reclaimed_slot_experts;
    if (next_reclaimed_slot_experts.size() < static_cast<size_t>(max_physical_slots)) {
      next_reclaimed_slot_experts.resize(static_cast<size_t>(max_physical_slots), -1);
    }
    for (int32_t s = target_phys; s < active_physical_slots; ++s) {
      const int32_t exp = next_slot_to_expert[static_cast<size_t>(s)];
      if (exp >= 0 && exp < num_experts) {
        next_reclaimed_slot_experts[static_cast<size_t>(s)] = exp;
        next_host_expert_to_slot[static_cast<size_t>(exp)] = -1;
      }
      next_slot_to_expert[static_cast<size_t>(s)] = -1;
    }

    cudaError_t copy_err = cudaMemcpy(
        d_expert_to_slot.get(), next_host_expert_to_slot.data(),
        static_cast<size_t>(num_experts) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (copy_err != cudaSuccess) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked device slot-map upload failed before elastic eviction: ",
                             cudaGetErrorString(copy_err));
    }

    slot_to_expert = std::move(next_slot_to_expert);
    host_expert_to_slot = std::move(next_host_expert_to_slot);
    reclaimed_slot_experts = std::move(next_reclaimed_slot_experts);
    residency_evict_gen.fetch_add(1, std::memory_order_release);

    bool all_unmapped = true;
    const size_t freed = vmm_resident_buf->ShrinkToSlots(target_phys, &all_unmapped);
    active_physical_slots = vmm_resident_buf->ActiveSlots();
    resident_slots = active_physical_slots;
    live_resident_slots = active_physical_slots;
    if (session_controller) {
      session_controller->BumpGraphGeneration();
    }
    out_freed = freed;
    if (!all_unmapped) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked VMM unmap failed on one or more pages; retained mapped handles.");
    }
    return Status::OK();
  } catch (const std::exception& ex) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked TryEvictElasticBytes exception: ", ex.what());
  } catch (...) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked TryEvictElasticBytes unknown exception.");
  }
}

size_t MoEPackedOffloadState::EvictElasticBytes(size_t min_bytes_to_free) noexcept {
  size_t freed = 0;
  static_cast<void>(TryEvictElasticBytes(min_bytes_to_free, freed));
  return freed;
}

Status MoEPackedOffloadState::TryRestoreElasticBytes(size_t& out_restored) noexcept {
  out_restored = 0;
  try {
    if (shared_primary || !vmm_resident_buf || !d_expert_to_slot) return Status::OK();
    std::unique_lock<std::shared_mutex> evict_lk(evict_mu);
    {
      std::lock_guard<std::mutex> lk(state_mu);
      if (active_physical_slots >= max_physical_slots && vmm_resident_buf->EvictedBytes() == 0) {
        return Status::OK();
      }
    }
    static_cast<void>(MoEPackedDecodePromoManager::Instance().Drain());
    MoEPackedDoorbellService::Instance().WaitUntilDoorbellIdle();

    int prev_dev = -1;
    const bool have_prev = (device_id >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess);
    const bool restore_dev = have_prev && prev_dev != device_id;
    if (device_id >= 0 && (!have_prev || prev_dev != device_id)) {
      cudaError_t dev_err = cudaSetDevice(device_id);
      if (dev_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked cudaSetDevice failed: ", cudaGetErrorString(dev_err));
      }
    }
    auto restore_guard = gsl::finally([prev_dev, restore_dev]() {
      if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    });
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked device sync failed before elastic restore: ", cudaGetErrorString(sync_err));
    }

    std::lock_guard<std::mutex> lk(state_mu);
    const size_t before_bytes = vmm_resident_buf->MappedBytes();
    const int32_t old_phys = active_physical_slots;
    const int32_t grown = vmm_resident_buf->GrowToSlots(max_physical_slots);
    if (grown <= old_phys) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked VMM GrowToSlots failed to grow past ", old_phys, " slots.");
    }

    std::vector<int32_t> next_slot_to_expert = slot_to_expert;
    std::vector<int32_t> next_reclaimed_slot_experts = reclaimed_slot_experts;
    if (next_reclaimed_slot_experts.size() < static_cast<size_t>(max_physical_slots)) {
      next_reclaimed_slot_experts.resize(static_cast<size_t>(max_physical_slots), -1);
    }
    if (static_cast<int32_t>(next_slot_to_expert.size()) < grown) {
      next_slot_to_expert.resize(static_cast<size_t>(grown), -1);
    }
    std::vector<int32_t> next_host_expert_to_slot = host_expert_to_slot;
    std::vector<float> slot_gu_sc;
    std::vector<float> slot_dn_sc;
    if (!host_gate_up_scales.empty()) slot_gu_sc.assign(static_cast<size_t>(grown), 1.0f);
    if (!host_down_scales.empty()) slot_dn_sc.assign(static_cast<size_t>(grown), 1.0f);
    for (int32_t s = 0; s < old_phys; ++s) {
      const int32_t e = next_slot_to_expert[static_cast<size_t>(s)];
      if (e >= 0 && e < num_experts) {
        if (!slot_gu_sc.empty()) slot_gu_sc[static_cast<size_t>(s)] = host_gate_up_scales[static_cast<size_t>(e)];
        if (!slot_dn_sc.empty()) slot_dn_sc[static_cast<size_t>(s)] = host_down_scales[static_cast<size_t>(e)];
      }
    }

    std::vector<int32_t> restored_evictable_experts;
    Status copy_status = Status::OK();
    for (int32_t s = old_phys; s < grown; ++s) {
      if (next_slot_to_expert[static_cast<size_t>(s)] >= 0) continue;
      const int32_t chosen = next_reclaimed_slot_experts[static_cast<size_t>(s)];
      if (chosen < 0 || chosen >= num_experts) continue;
      if (next_host_expert_to_slot[static_cast<size_t>(chosen)] >= 0 || IsPeerResident(chosen)) {
        next_reclaimed_slot_experts[static_cast<size_t>(s)] = -1;
        continue;
      }
      if (cudaMemcpy(gpu_gate_bank + static_cast<size_t>(s) * gate_exp_bytes,
                     host_gate_w + static_cast<size_t>(chosen) * host_gate_exp_stride,
                     gate_exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(gpu_up_bank + static_cast<size_t>(s) * up_exp_bytes,
                     host_up_w + static_cast<size_t>(chosen) * host_up_exp_stride,
                     up_exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(gpu_down_bank + static_cast<size_t>(s) * down_exp_bytes,
                     host_down_w + static_cast<size_t>(chosen) * down_exp_bytes,
                     down_exp_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaError_t err = cudaGetLastError();
        copy_status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                      "MoEPacked restore expert upload failed: ", cudaGetErrorString(err));
        break;
      }
      next_slot_to_expert[static_cast<size_t>(s)] = chosen;
      next_reclaimed_slot_experts[static_cast<size_t>(s)] = -1;
      next_host_expert_to_slot[static_cast<size_t>(chosen)] = s;
      if (!slot_gu_sc.empty()) slot_gu_sc[static_cast<size_t>(s)] = host_gate_up_scales[static_cast<size_t>(chosen)];
      if (!slot_dn_sc.empty()) slot_dn_sc[static_cast<size_t>(s)] = host_down_scales[static_cast<size_t>(chosen)];
      if (!is_evictable_host_expert.empty() &&
          static_cast<size_t>(chosen) < is_evictable_host_expert.size() &&
          is_evictable_host_expert[static_cast<size_t>(chosen)] != 0) {
        restored_evictable_experts.push_back(chosen);
      }
    }

    if (!restored_evictable_experts.empty()) {
      onnxruntime::cuda::QMoESessionController::EvictUploadedHostPages(source_desc, restored_evictable_experts);
    }

    bool uploads_ok = true;
    if (d_res_gate_up_scales && !slot_gu_sc.empty()) {
      if (cudaMemcpy(d_res_gate_up_scales.get(), slot_gu_sc.data(),
                     static_cast<size_t>(grown) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        uploads_ok = false;
      }
    }
    if (uploads_ok && d_res_down_scales && !slot_dn_sc.empty()) {
      if (cudaMemcpy(d_res_down_scales.get(), slot_dn_sc.data(),
                     static_cast<size_t>(grown) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        uploads_ok = false;
      }
    }
    if (uploads_ok) {
      if (cudaMemcpy(d_expert_to_slot.get(), next_host_expert_to_slot.data(),
                     static_cast<size_t>(num_experts) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        uploads_ok = false;
      }
    }
    if (!uploads_ok) {
      cudaError_t err = cudaGetLastError();
      // Device tables failed to publish; keep prior host mappings and active_physical_slots so restored slots remain cold.
      const size_t after_bytes = vmm_resident_buf->MappedBytes();
      out_restored = after_bytes >= before_bytes ? (after_bytes - before_bytes) : 0;
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked restore metadata upload failed: ", cudaGetErrorString(err));
    }

    slot_to_expert = std::move(next_slot_to_expert);
    host_expert_to_slot = std::move(next_host_expert_to_slot);
    reclaimed_slot_experts = std::move(next_reclaimed_slot_experts);
    active_physical_slots = grown;
    resident_slots = grown;
    live_resident_slots = grown;
    if (session_controller) {
      session_controller->BumpGraphGeneration();
    }
    const size_t after_bytes = vmm_resident_buf->MappedBytes();
    out_restored = after_bytes >= before_bytes ? (after_bytes - before_bytes) : 0;
    if (copy_status.IsOK() && grown < max_physical_slots) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "MoEPacked VMM partially restored ", grown, " of ", max_physical_slots, " slots.");
    }
    return copy_status;
  } catch (const std::exception& ex) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked TryRestoreElasticBytes exception: ", ex.what());
  } catch (...) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoEPacked TryRestoreElasticBytes unknown exception.");
  }
}

size_t MoEPackedOffloadState::RestoreElasticBytes() noexcept {
  size_t restored = 0;
  static_cast<void>(TryRestoreElasticBytes(restored));
  return restored;
}

MoEPackedOffloadState::~MoEPackedOffloadState() {
#if defined(_WIN32)
  {
    std::lock_guard<std::mutex> lk(g_moepacked_mapped_layers_mu);
    const auto it = g_moepacked_mapped_layers.find({session_controller.get(), layer_index});
    if (it != g_moepacked_mapped_layers.end() && it->second == this) {
      g_moepacked_mapped_layers.erase(it);
    }
  }
#endif
  if (!shared_primary && session_controller) {
    SharedMoEPackedPrimaryRegistry::Unregister(session_controller.get(), layer_index);
  }
  MoEPackedDoorbellService::Instance().Unregister(this);
  MoEPackedDecodePromoManager::Instance().Unregister(this);
  const std::string res_env = GetEnvironmentVar("ORT_QMOE_SHARED_RESIDENT_LOG");
  const std::string cpu_env = GetEnvironmentVar("ORT_QMOE_SHARED_CPU_TIMING");
  const bool log_res = !res_env.empty() && res_env != "0";
  const bool log_cpu = !cpu_env.empty() && cpu_env != "0";
  const uint64_t d_calls = decode_calls.load();
  const uint64_t d_routes = decode_routes.load();
  const uint64_t d_cold_routes = decode_cold_routes.load();
  const uint64_t d_hit_routes = d_routes >= d_cold_routes ? (d_routes - d_cold_routes) : 0;
  const uint64_t p_routes = prefill_routes.load();
  const uint64_t p_hits = prefill_hit_routes.load();
  const int eff_layer = layer_index >= 0 ? layer_index : 0;
  if (log_res) {
    const size_t logged_pinned_bytes =
        (session_controller && session_controller->PinnedBudget() &&
         session_controller->PinnedBudget()->GetStats().peak > 0)
            ? session_controller->PinnedBudget()->GetStats().peak
            : (MoEPackedSharedPrefillWaveStaging::kWaveExperts * slot_bytes);
    const int logged_slots = shared_primary ? 0 : resident_slots;
    std::fprintf(stderr,
                 "QMoEOffload staging layer=%d weight_banks=2 pinned_bytes=%zu\n"
                 "QMoEOffload resident layer=%d slots=%d hit_routes=%llu routes=%llu promotions=%llu\n"
                 "QMoEOffload resident_phase layer=%d phase=0 hit_routes=%llu routes=%llu\n"
                 "QMoEOffload resident_phase layer=%d phase=1 hit_routes=%llu routes=%llu\n"
                 "QMoEOffload stream layer=%d tiles=%llu experts=%llu routes=%llu cpu_routes=0 waves=%llu reused_promotions=0 "
                 "staged_experts=%llu\n"
                 "QMoEOffload peer layer=%d devices=%zu slots=%d prefill_routes=%llu decode_launches=%llu\n",
                 eff_layer, logged_pinned_bytes,
                 eff_layer, logged_slots,
                 static_cast<unsigned long long>(p_hits + d_hit_routes),
                 static_cast<unsigned long long>(p_routes + d_routes),
                 static_cast<unsigned long long>(total_promotions.load()),
                 eff_layer, static_cast<unsigned long long>(p_hits), static_cast<unsigned long long>(p_routes),
                 eff_layer, static_cast<unsigned long long>(d_hit_routes), static_cast<unsigned long long>(d_routes),
                 eff_layer,
                 static_cast<unsigned long long>(stream_tiles.load()),
                 static_cast<unsigned long long>(stream_experts.load()),
                 static_cast<unsigned long long>(stream_routes.load()),
                 static_cast<unsigned long long>(stream_waves.load()),
                 static_cast<unsigned long long>(stream_staged_experts.load()),
                 eff_layer, peer_devices.size(), peer_resident_slots,
                 static_cast<unsigned long long>(prefill_peer_routes.load()),
                 static_cast<unsigned long long>(peer_decode_launches.load()));
    if (d_borrowed_weights) {
      const auto lent = std::count(slot_to_expert.begin(), slot_to_expert.begin() + resident_slots, kLentSlot);
      const auto borrowed = std::count_if(slot_to_expert.begin() + resident_slots, slot_to_expert.end(),
                                          [](int e) { return e >= 0; });
      std::fprintf(stderr,
                   "QMoEOffload loans layer=%d lent=%lld borrowed=%lld host_spares=%zu mapped_experts=%llu "
                   "live=%d expert_bytes=%zu demoted=%llu\n",
                   eff_layer, static_cast<long long>(lent), static_cast<long long>(borrowed),
                   free_host_slots.size(), static_cast<unsigned long long>(decode_mapped_experts),
                   live_resident_slots, slot_bytes, static_cast<unsigned long long>(demoted_host_slots.load()));
    }
  }
  if (log_cpu) {
    MoEPackedCpuCallHistogram::Instance().PrintOnce();
    std::fprintf(stderr,
                 "QMoEOffload cpu layer=%d calls=%llu routes=%llu cold_routes=%llu cold_experts=%llu "
                 "cpu_us=%llu classify_us=0 gap_in_us=0 gap_in_n=0 gap_out_us=0 gap_out_n=0 "
                 "t1_us=%llu t2_us=%llu t3_us=0 inter_n=0 prep_us=%llu fc1_us=%llu fc2_us=%llu write_us=0 threads=%d "
                 "fused_calls=%llu verify_calls=%llu verify_mismatch=%llu\n",
                 eff_layer,
                 static_cast<unsigned long long>(d_calls),
                 static_cast<unsigned long long>(d_routes),
                 static_cast<unsigned long long>(d_cold_routes),
                 static_cast<unsigned long long>(decode_cold_experts.load()),
                 static_cast<unsigned long long>(decode_cpu_us.load()),
                 static_cast<unsigned long long>(decode_fc1_us.load()),
                 static_cast<unsigned long long>(decode_fc2_us.load()),
                 static_cast<unsigned long long>(decode_prep_us.load()),
                 static_cast<unsigned long long>(decode_fc1_us.load()),
                 static_cast<unsigned long long>(decode_fc2_us.load()),
                 cpu_threads,
                 static_cast<unsigned long long>(decode_fused_calls.load()),
                 static_cast<unsigned long long>(decode_verify_calls.load()),
                 static_cast<unsigned long long>(decode_verify_mismatches.load()));
    if (temporal_prefetch_count) {
      std::fprintf(stderr, "QMoEOffload temporal layer=%d calls=%llu prefetched=%llu hits=%llu complete=%llu\n",
                   eff_layer, static_cast<unsigned long long>(prefetch_calls),
                   static_cast<unsigned long long>(prefetch_experts), static_cast<unsigned long long>(prefetch_hits),
                   static_cast<unsigned long long>(prefetch_complete));
    }
  }
  if (!peer_devices.empty()) {
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (auto& pd : peer_devices) {
      if (pd.device_id >= 0 && cudaSetDevice(pd.device_id) == cudaSuccess) {
        if (pd.gpu_resident_buf) {
          static_cast<void>(cudaFree(pd.gpu_resident_buf));
        }
        if (pd.d_decode_ws) {
          static_cast<void>(cudaFree(pd.d_decode_ws));
        }
        if (pd.d_gate_up_scales) {
          static_cast<void>(cudaFree(pd.d_gate_up_scales));
        }
        if (pd.d_down_scales) {
          static_cast<void>(cudaFree(pd.d_down_scales));
        }
      }
      pd.gpu_resident_buf = nullptr;
      pd.d_gate_up_scales = nullptr;
      pd.d_down_scales = nullptr;
      pd.gpu_gate_bank = nullptr;
      pd.gpu_up_bank = nullptr;
      pd.gpu_down_bank = nullptr;
      pd.d_decode_ws = nullptr;
      pd.d_peer_pinned_on_peer = nullptr;
      pd.d_primary_pinned_on_peer = nullptr;
    }
    if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
    peer_devices.clear();
  }
  if (h_peer_decode_pinned) {
    static_cast<void>(cudaFreeHost(h_peer_decode_pinned));
    h_peer_decode_pinned = nullptr;
    d_peer_decode_pinned_primary = nullptr;
  }
  FreeDecodePinned();
  if (!registered_cold_spans.empty()) {
    static_cast<void>(cudaDeviceSynchronize());
    for (const auto& [p0, p1] : registered_cold_spans) {
      MoEPackedColdUvaRegistry::Instance().ReleaseSpan(p0, p1);
    }
    registered_cold_spans.clear();
  }
}

void MoEPackedOffloadState::PostMappedNonResidentPrefetch() const {
#if defined(_WIN32)
  const MoEPackedOffloadState* owner = EffectiveOwner();
  if (!owner->IsDirectFileMapped()) return;
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (!GlobalMemoryStatusEx(&ms) || ms.ullAvailPhys < (2ULL << 30)) {
    return;
  }
  std::vector<int32_t> host_slot_snap;
  uint64_t snap_gen = 0;
  {
    std::lock_guard<std::mutex> slk(owner->state_mu);
    host_slot_snap = owner->host_expert_to_slot;
    snap_gen = owner->residency_evict_gen.load(std::memory_order_acquire);
  }
  if (owner->mapped_prefetch_completed_gen->load(std::memory_order_acquire) >= snap_gen &&
      ms.ullTotalPhys >= (48ULL << 30) && ms.ullAvailPhys >= (4ULL << 30)) {
    return;
  }
  auto skip_expert = [&](int e) noexcept -> bool {
    const size_t idx = static_cast<size_t>(e);
    if (idx < host_slot_snap.size() && host_slot_snap[idx] >= 0) return true;
    if (idx < owner->peer_expert_to_slot.size() && owner->peer_expert_to_slot[idx] >= 0) return true;
    if (idx < owner->is_evictable_host_expert.size() && owner->is_evictable_host_expert[idx] != 0) return true;
    return false;
  };
  const bool fused_host = !owner->is_var_cptc && (owner->host_gate_exp_stride == owner->gate_exp_bytes + owner->up_exp_bytes);
  std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
  ranges.reserve(256);
  if (owner->is_var_cptc) {
    for (int e = 0; e < owner->num_experts; ++e) {
      if (skip_expert(e)) continue;
      const size_t idx = static_cast<size_t>(e);
      ranges.push_back({const_cast<uint8_t*>(owner->host_gate_w + owner->var_host_gate_off[idx]),
                        owner->var_expert_gate_bytes[idx]});
      if (owner->var_expert_up_bytes[idx] > 0) {
        ranges.push_back({const_cast<uint8_t*>(owner->host_up_w + owner->var_host_up_off[idx]),
                          owner->var_expert_up_bytes[idx]});
      }
      ranges.push_back({const_cast<uint8_t*>(owner->host_down_w + owner->var_host_down_off[idx]),
                        owner->var_expert_down_bytes[idx]});
    }
  } else {
    for (int e = 0; e < owner->num_experts;) {
      if (skip_expert(e)) {
        ++e;
        continue;
      }
      int end_e = e + 1;
      while (end_e < owner->num_experts && !skip_expert(end_e)) {
        ++end_e;
      }
      const size_t span = static_cast<size_t>(end_e - e);
      if (fused_host) {
        ranges.push_back({const_cast<uint8_t*>(owner->host_gate_w + static_cast<size_t>(e) * owner->host_gate_exp_stride),
                          span * owner->host_gate_exp_stride});
      } else {
        ranges.push_back({const_cast<uint8_t*>(owner->host_gate_w + static_cast<size_t>(e) * owner->host_gate_exp_stride),
                          span * owner->gate_exp_bytes});
        ranges.push_back({const_cast<uint8_t*>(owner->host_up_w + static_cast<size_t>(e) * owner->host_up_exp_stride),
                          span * owner->up_exp_bytes});
      }
      ranges.push_back({const_cast<uint8_t*>(owner->host_down_w + static_cast<size_t>(e) * owner->down_exp_bytes),
                        span * owner->down_exp_bytes});
      e = end_e;
    }
  }
  if (!ranges.empty()) {
    MoEPackedMappedPrefetchService::Instance().Post(
        std::move(ranges), MoEPackedPrefillMemPriority(), owner->mapped_prefetch_completed_gen, snap_gen);
  }
#endif
}

#if ORT_MOE_PACKED_CPU_X86_64
// Rank the last step's cold experts by their ordered eight-step history. Stop when this layer rings.
void MoEPackedOffloadState::PrefetchColdWeights() {
  if (!h_decode_pinned || recent_cold.empty()) return;
  const volatile int32_t* doorbell = &h_decode_pinned->doorbell_seq;
  const int32_t previous = last_seen_seq;
  for (int i = 0; i < temporal_prefetch_count; ++i) {
    if (*doorbell != previous) return;
    int best = -1;
    int score = 127;
    for (int e = 0; e < num_experts; ++e) {
      if (recent_cold[e] > score && host_expert_to_slot[e] < 0 && GetHostSlot(e) &&
          (i == 0 || e != warmed_experts[0])) {
        score = recent_cold[e];
        best = e;
      }
    }
    if (best < 0 || *doorbell != previous) return;
    const uint8_t* gate = ColdGatePtr(best);
    const uint8_t* up = ColdUpPtr(best);
    const auto& domains = MoEPackedCpuDomains::ForThreads(cpu_threads);
    struct alignas(64) Cursor {
      std::atomic<int> next{0};
    };
    Cursor work[MoEPackedCpuDomains::kMaxDomains];
    constexpr int kRowsPerItem = 8;
    const int n = (inter_size + kRowsPerItem - 1) / kRowsPerItem;
    std::atomic<int> completed{0};
    MoEPackedParallelPool::Instance().ParallelFor(cpu_threads, cpu_threads, [&](int) {
      const int domain = domains.Current();
      const int begin = domains.RangeBegin(domain, n);
      const int span = domains.RangeBegin(domain + 1, n) - begin;
      int touched = 0;
      for (int j; *doorbell == previous && (j = work[domain].next.fetch_add(1, std::memory_order_relaxed)) < span;) {
        const size_t row = static_cast<size_t>(begin + j) * kRowsPerItem;
        const size_t rows = std::min<size_t>(kRowsPerItem, inter_size - row);
        for (size_t x = 0; x < rows * gate_row_bytes; x += 64) {
          _mm_prefetch(reinterpret_cast<const char*>(gate + row * gate_row_bytes + x), _MM_HINT_T1);
        }
        for (size_t x = 0; x < rows * up_row_bytes; x += 64) {
          _mm_prefetch(reinterpret_cast<const char*>(up + row * up_row_bytes + x), _MM_HINT_T1);
        }
        ++touched;
      }
      if (touched) completed.fetch_add(touched, std::memory_order_relaxed);
    });
    ++prefetch_experts;
    if (completed.load(std::memory_order_relaxed) == n) ++prefetch_complete;
    warmed_experts[i] = best;
    if (i == 0) ++prefetch_calls;
  }
}
#endif

namespace {

// Optional decode-routing histogram for building an expert popularity profile (expert-profile.bin):
// ORT_MOE_PACKED_EXPERT_COUNTS=<path> counts how often each (layer, expert) is routed in offload decode steps and
// rewrites <path> as "layer expert count" lines every kFlushEvery steps and at exit.
class MoEPackedExpertCounts {
 public:
  static MoEPackedExpertCounts& Instance() {
    static MoEPackedExpertCounts inst;
    return inst;
  }

  bool Enabled() const noexcept { return !path_.empty(); }

  void Add(int layer, const int32_t* experts, int count, int num_experts) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& c = counts_[layer];
    if (c.size() < static_cast<size_t>(num_experts)) c.resize(static_cast<size_t>(num_experts), 0);
    for (int i = 0; i < count; ++i) {
      const int e = experts[i];
      if (e >= 0 && e < num_experts) ++c[static_cast<size_t>(e)];
    }
    if (++steps_ % kFlushEvery == 0) FlushLocked();
  }

  ~MoEPackedExpertCounts() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!counts_.empty()) FlushLocked();
  }

 private:
  static constexpr uint64_t kFlushEvery = 1u << 14;

  MoEPackedExpertCounts() : path_(GetEnvironmentVar("ORT_MOE_PACKED_EXPERT_COUNTS")) {}

  void FlushLocked() {
    std::ofstream out(path_, std::ios::trunc);
    for (const auto& [layer, c] : counts_) {
      for (size_t e = 0; e < c.size(); ++e) out << layer << ' ' << e << ' ' << c[e] << '\n';
    }
  }

  std::string path_;
  std::mutex mu_;
  std::map<int, std::vector<uint64_t>> counts_;
  uint64_t steps_{0};
};

}  // namespace

void MoEPackedOffloadState::RunColdDecodeStep() {
  const auto t0 = std::chrono::steady_clock::now();
  const int nrows = std::clamp<int>(h_decode_pinned->num_rows, 0, kMoEPackedMaxDecodeRows);
  const int ccount = std::clamp<int>(h_decode_pinned->cold_count, 0, kMoEPackedMaxDecodeRoutes);
  // Query the run controls here instead of latching state in ComputeInternal, which CUDA graph replay never calls.
  if (InWarmup()) {
    if (nrows > 0 && ccount > 0) {
      std::memset(h_decode_pinned->host_cold_output, 0, static_cast<size_t>(nrows * hidden_size) * sizeof(float));
    }
    return;
  }
  if (MoEPackedExpertCounts::Instance().Enabled() && nrows > 0) {
    MoEPackedExpertCounts::Instance().Add(layer_index, h_decode_pinned->all_topk_experts,
                                          std::min(nrows * k, kMoEPackedMaxDecodeRoutes), num_experts);
  }
  decode_calls.fetch_add(1, std::memory_order_relaxed);
  decode_routes.fetch_add(static_cast<uint64_t>(nrows * k), std::memory_order_relaxed);
  decode_cold_routes.fetch_add(static_cast<uint64_t>(ccount), std::memory_order_relaxed);

  MoEPackedOffloadState* owner = EffectiveOwner();
  // Continuously update per-expert EMA routing counts on the physical bank owner, weighting the anchor + first 2
  // high-confidence draft rows at 1.0 and speculative tail rows at 0.35 so rejected tail drafts do not pollute the
  // GPU expert cache working set.
  if (owner->is_adaptive && owner->live_resident_slots > 0 && nrows > 0 &&
      static_cast<int>(owner->expert_ema.size()) >= num_experts) {
    const std::lock_guard score_lock(owner->decode_scores_mutex);
    ++owner->decode_ema_steps;
    for (int e = 0; e < num_experts; ++e) {
      owner->expert_ema[static_cast<size_t>(e)] *= 0.965f;
    }
    const int total_r = std::min(nrows * k, kMoEPackedMaxDecodeRoutes);
    const int prefix_r = std::min(3 * k, total_r);
    for (int r = 0; r < total_r; ++r) {
      const int e = h_decode_pinned->all_topk_experts[r];
      if (e >= 0 && e < num_experts) {
        owner->expert_ema[static_cast<size_t>(e)] += (r < prefix_r) ? 1.0f : 0.35f;
      }
    }
    if (ccount > 0) {
      owner->has_decode_misses.store(true, std::memory_order_relaxed);
    }
  }

  if (ccount <= 0 || nrows <= 0) {
    if (!recent_cold.empty()) {
      for (auto& history : recent_cold) history >>= 1;
      warmed_experts.fill(-1);
    }
    if (owner->d_borrowed_weights) {
      const std::lock_guard score_lock(owner->decode_scores_mutex);
      owner->exposed_misses_ema *= 0.92f;
    }
    return;
  }

  // 1. Group cold routes by unique expert
  using ColdExpertGroup = MoEPackedColdGroup;
  ColdExpertGroup groups[kMoEPackedMaxDecodeRoutes];
  int num_groups = 0;
  for (int i = 0; i < ccount; ++i) {
    const int r = h_decode_pinned->cold_routes[i];
    const int exp = h_decode_pinned->cold_experts[i];
    const float sc = h_decode_pinned->cold_scales[i];
    const int trow = r / k;
    if (exp < 0 || exp >= num_experts || trow < 0 || trow >= nrows || sc == 0.0f) continue;
    int g_idx = -1;
    for (int g = 0; g < num_groups; ++g) {
      if (groups[g].expert == exp) {
        g_idx = g;
        break;
      }
    }
    if (g_idx < 0) {
      g_idx = num_groups++;
      groups[g_idx].expert = exp;
      groups[g_idx].count = 0;
    }
    if (groups[g_idx].count < kMoEPackedMaxDecodeRows) {
      const int idx = groups[g_idx].count++;
      groups[g_idx].token_rows[idx] = trow;
      groups[g_idx].scales[idx] = sc;
    }
  }
  decode_cold_experts.fetch_add(static_cast<uint64_t>(num_groups), std::memory_order_relaxed);
  if (owner->d_borrowed_weights) {
    for (int g = 0; g < num_groups; ++g) owner->decode_mapped_experts += !owner->IsColdPinned(groups[g].expert);
  }
  if (!recent_cold.empty()) {
    std::array<bool, 512> routed{};
    for (int g = 0; g < num_groups; ++g) routed[groups[g].expert] = true;
    for (int e : warmed_experts) {
      if (e >= 0 && routed[e]) ++prefetch_hits;
    }
    warmed_experts.fill(-1);
    for (size_t e = 0; e < recent_cold.size(); ++e) {
      recent_cold[e] = static_cast<uint8_t>((recent_cold[e] >> 1) | (routed[e] ? 128 : 0));
    }
  }
  if (owner->d_borrowed_weights) {
    const std::lock_guard score_lock(owner->decode_scores_mutex);
    owner->exposed_misses_ema +=
        0.08f * (std::max(0.0f, static_cast<float>(num_groups) - 1.5f) - owner->exposed_misses_ema);
  }
  if (num_groups <= 0) {
    std::memset(h_decode_pinned->host_cold_output, 0, static_cast<size_t>(nrows * hidden_size) * sizeof(float));
    return;
  }
  decode_touched_evictable_experts.clear();
  if (!owner->is_evictable_host_expert.empty()) {
    for (int g = 0; g < num_groups; ++g) {
      const int exp = groups[g].expert;
      if (exp >= 0 && static_cast<size_t>(exp) < owner->is_evictable_host_expert.size() &&
          owner->is_evictable_host_expert[static_cast<size_t>(exp)] != 0) {
        decode_touched_evictable_experts.push_back(exp);
      }
    }
    if (!decode_touched_evictable_experts.empty()) {
      owner->prefill_touched_evictable.store(true, std::memory_order_relaxed);
    }
  }

  const bool all_quantized_weights =
      !gguf_quant::IsUnquantizedGgmlType(gate_type) &&
      !gguf_quant::IsUnquantizedGgmlType(up_type) &&
      !gguf_quant::IsUnquantizedGgmlType(down_type) &&
      gguf_quant::SupportsGgufQ8VecDotCpu(gate_type) &&
      gguf_quant::SupportsGgufQ8VecDotCpu(up_type) &&
      gguf_quant::SupportsGgufQ8VecDotCpu(down_type);
  const bool use_q8_dot =
      CpuQ8DotRequested() &&
      !situ_activation &&
      host_gate_up_scales.empty() &&
      host_down_scales.empty() &&
      all_quantized_weights &&
      ((hidden_size % 32) == 0) && ((inter_size % 32) == 0);

  const int q8_blocks_per_hidden = hidden_size / 32;
  const int q8_blocks_per_inter = inter_size / 32;
  if (use_q8_dot && x_q8_buf.size() < static_cast<size_t>(nrows * q8_blocks_per_hidden)) {
    x_q8_buf.resize(static_cast<size_t>(kMoEPackedMaxDecodeRows * (kMoEPackedMaxHiddenSize / 32)));
  }

  // 2. Convert the input rows that a cold expert reads from BF16/FP16 to FP32 + Q8 (single-thread ~2 us per row
  // avoids a cross-CCD SpinPool barrier)
  bool row_used[kMoEPackedMaxDecodeRows] = {};
  for (int g = 0; g < num_groups; ++g) {
    for (int i = 0; i < groups[g].count; ++i) row_used[groups[g].token_rows[i]] = true;
  }
  for (int r = 0; r < nrows; ++r) {
    if (!row_used[r]) continue;
    const uint16_t* src = h_decode_pinned->host_input + static_cast<size_t>(r) * hidden_size;
    float* dst = x_f32_buf.data() + static_cast<size_t>(r) * kMoEPackedMaxHiddenSize;
#if ORT_MOE_PACKED_CPU_X86_64
    if (UseAvx512VnniCpuKernels()) {
      moe_packed_cpu::ConvertActRowToFloatAvx512(src, is_bf16, hidden_size, dst, nullptr);
    } else
#endif
        if (is_bf16) {
#if ORT_MOE_PACKED_CPU_X86_64
      if (UseAvx2CpuKernels()) {
        moe_packed_cpu::ConvertBf16ToFp32Avx2(src, dst, hidden_size);
      } else
#endif
      {
        for (int c = 0; c < hidden_size; ++c) {
          dst[c] = gguf_quant::Bf16BitsToFloatCpu(src[c]);
        }
      }
    } else {
      for (int c = 0; c < hidden_size; ++c) {
        dst[c] = gguf_quant::Fp16BitsToFloatCpu(src[c]);
      }
    }
    if (use_q8_dot) {
#if ORT_MOE_PACKED_CPU_X86_64
      QuantizeRowQ8BestCpu(dst, hidden_size, x_q8_buf.data() + static_cast<size_t>(r) * q8_blocks_per_hidden);
#else
      gguf_quant::QuantizeRowQ8Cpu(dst, hidden_size, x_q8_buf.data() + static_cast<size_t>(r) * q8_blocks_per_hidden);
#endif
    }
  }

  // Assign flat route offset for each group's routes
  int group_route_base[kMoEPackedMaxDecodeRoutes];
  int total_active_routes = 0;
  for (int g = 0; g < num_groups; ++g) {
    group_route_base[g] = total_active_routes;
    total_active_routes += groups[g].count;
  }
#if defined(_WIN32)
  if (owner->IsDirectFileMapped() && num_groups > 0) {
    static const int decode_pf_mode =
        ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_DECODE_PREFETCH", 2);
    static const bool decode_pf_explicit = !GetEnvironmentVar("ORT_QMOE_WIN_DECODE_PREFETCH").empty();
    if (decode_pf_mode == 1 || decode_pf_mode == 2) {
      bool skip_covered_non_evictable = false;
      if (!decode_pf_explicit &&
          owner->mapped_prefetch_completed_gen->load(std::memory_order_acquire) >=
              owner->residency_evict_gen.load(std::memory_order_acquire)) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys >= (48ULL << 30) && ms.ullAvailPhys >= (4ULL << 30)) {
          skip_covered_non_evictable = true;
        }
      }
      const bool fused_host =
          !owner->is_var_cptc && (owner->host_gate_exp_stride == owner->gate_exp_bytes + owner->up_exp_bytes);
      std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
      ranges.reserve(static_cast<size_t>(num_groups) * (fused_host ? 2 : 3));
      for (int g = 0; g < num_groups; ++g) {
        const int exp = groups[g].expert;
        const bool is_evictable =
            (exp >= 0 && static_cast<size_t>(exp) < owner->is_evictable_host_expert.size() &&
             owner->is_evictable_host_expert[static_cast<size_t>(exp)] != 0);
        if (skip_covered_non_evictable && !is_evictable) continue;
        if (fused_host) {
          ranges.push_back({const_cast<uint8_t*>(owner->host_gate_w + static_cast<size_t>(exp) * owner->host_gate_exp_stride),
                            owner->host_gate_exp_stride});
          ranges.push_back({const_cast<uint8_t*>(owner->host_down_w + static_cast<size_t>(exp) * owner->down_exp_bytes),
                            owner->down_exp_bytes});
        } else {
          // Per-expert pointers and sizes also cover variable-rate CPTC (141) containers, which have no fixed stride.
          ranges.push_back({const_cast<uint8_t*>(owner->ColdGatePtr(exp)), owner->ExpertGateBytes(exp)});
          if (owner->ExpertUpBytes(exp) > 0) {
            ranges.push_back({const_cast<uint8_t*>(owner->ColdUpPtr(exp)), owner->ExpertUpBytes(exp)});
          }
          ranges.push_back({const_cast<uint8_t*>(owner->ColdDownPtr(exp)), owner->ExpertDownBytes(exp)});
        }
      }
      if (!ranges.empty()) {
        if (decode_pf_mode == 2) {
          MoEPackedMappedPrefetchService::Instance().Post(std::move(ranges), 0);
        } else {
          static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), static_cast<ULONG_PTR>(ranges.size()),
                                                  ranges.data(), 0));
        }
      }
    }
  }
#endif
  if (inter_buf.size() < static_cast<size_t>(total_active_routes) * inter_size) {
    inter_buf.resize(static_cast<size_t>(total_active_routes) * inter_size);
  }
  if (use_q8_dot && inter_q8_buf.size() < static_cast<size_t>(total_active_routes) * q8_blocks_per_inter) {
    inter_q8_buf.resize(static_cast<size_t>(total_active_routes) * q8_blocks_per_inter);
  }
  const auto t_prep = std::chrono::steady_clock::now();
  const auto elapsed_us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
  };

  if (gguf_quant::IsTrellisMoEAnyType(gate_type)) {
    const int64_t fc1_us = RunColdDecodeExl3(groups, num_groups, group_route_base, nrows);
    const auto t_end = std::chrono::steady_clock::now();
    const int64_t prep_us = elapsed_us(t0, t_prep);
    const int64_t total_us = elapsed_us(t0, t_end);
    decode_prep_us.fetch_add(static_cast<uint64_t>(prep_us), std::memory_order_relaxed);
    decode_fc1_us.fetch_add(static_cast<uint64_t>(fc1_us), std::memory_order_relaxed);
    decode_fc2_us.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, total_us - prep_us - fc1_us)),
                            std::memory_order_relaxed);
    decode_cpu_us.fetch_add(static_cast<uint64_t>(total_us), std::memory_order_relaxed);
    return;
  }

  // The fused job (RunColdDecodeFusedQ8) gives bitwise the same outputs as the two passes below. Set
  // ORT_MOE_PACKED_CPU_FUSED=0 to run the passes instead, or ORT_MOE_PACKED_CPU_VERIFY=1 to run both and count the
  // output words that differ.
  static const bool fused_enabled = GetEnvironmentVar("ORT_MOE_PACKED_CPU_FUSED") != "0";
  static const bool verify_fused = [] {
    const std::string v = GetEnvironmentVar("ORT_MOE_PACKED_CPU_VERIFY");
    return !v.empty() && v != "0";
  }();
  std::vector<float> fused_out;
#if ORT_MOE_PACKED_CPU_X86_64
  if (use_q8_dot && fused_enabled) {
    const int64_t fused_fc1_us = RunColdDecodeFusedQ8(groups, num_groups, group_route_base, nrows);
    decode_fused_calls.fetch_add(1, std::memory_order_relaxed);
    if (!verify_fused) {
      const auto t_end = std::chrono::steady_clock::now();
      const int64_t prep_us = elapsed_us(t0, t_prep);
      const int64_t total_us = elapsed_us(t0, t_end);
      decode_prep_us.fetch_add(static_cast<uint64_t>(prep_us), std::memory_order_relaxed);
      decode_fc1_us.fetch_add(static_cast<uint64_t>(fused_fc1_us), std::memory_order_relaxed);
      decode_fc2_us.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, total_us - prep_us - fused_fc1_us)),
                              std::memory_order_relaxed);
      decode_cpu_us.fetch_add(static_cast<uint64_t>(total_us), std::memory_order_relaxed);
      if (MoEPackedCpuCallHistogram::Enabled() &&
          decode_calls.load(std::memory_order_relaxed) > MoEPackedCpuCallHistogram::SkipCalls()) {
        MoEPackedCpuCallHistogram::Instance().Record(total_active_routes, prep_us, fused_fc1_us, total_us);
      }
      return;
    }
    fused_out.assign(h_decode_pinned->host_cold_output,
                     h_decode_pinned->host_cold_output + static_cast<size_t>(nrows) * hidden_size);
  }
#else
  static_cast<void>(fused_enabled);
#endif

  // 3. Pass 1: Parallel FC1 (64-channel tiles + 8-row ZMM VNNI + vectorized AVX-512 SwiGLU + Q8 quant)
  constexpr int kFc1TileCh = 64;
  constexpr int kFc2TileCols = 32;
  const int fc1_tiles_per_group = (inter_size + kFc1TileCh - 1) / kFc1TileCh;
  const int total_fc1_tasks = num_groups * fc1_tiles_per_group;
  const int total_fc2_tasks = (hidden_size + kFc2TileCols - 1) / kFc2TileCols;
#if ORT_MOE_PACKED_CPU_X86_64
  const bool use_avx2 = UseAvx2CpuKernels();
  const bool use_avx512_swiglu = UseAvx512VnniCpuKernels();
#endif

  MoEPackedParallelPool::Instance().ParallelFor(cpu_threads, total_fc1_tasks, [&](int task_idx) {
    {
      const int g = task_idx / fc1_tiles_per_group;
      const int tile_idx = task_idx - g * fc1_tiles_per_group;
      const int ch_start = tile_idx * kFc1TileCh;
      const int ch_end = std::min(inter_size, ch_start + kFc1TileCh);
      const int tile_ch = ch_end - ch_start;
      const int exp = groups[g].expert;
      const int R = groups[g].count;
      float* group_inter = inter_buf.data() + static_cast<size_t>(group_route_base[g]) * inter_size;
      const uint8_t* exp_gate_base = ColdGatePtr(exp);
      const uint8_t* exp_up_base = ColdUpPtr(exp);

      if (use_q8_dot) {
        const gguf_quant::GgufQ8Block* x_q8_ptrs[kMoEPackedMaxDecodeRows];
        for (int r = 0; r < R; ++r) {
          x_q8_ptrs[r] = x_q8_buf.data() + static_cast<size_t>(groups[g].token_rows[r]) * q8_blocks_per_hidden;
        }
        float gate_tile[kMoEPackedMaxDecodeRows][kFc1TileCh];
        float up_tile[kMoEPackedMaxDecodeRows][kFc1TileCh];
        int j = ch_start;
#if ORT_MOE_PACKED_CPU_X86_64
        if ((R == 1 || R == 2) && gate_type == up_type) {
          for (; j + 4 <= ch_end; j += 4) {
            const int loc_j = j - ch_start;
            const uint8_t* g0 = exp_gate_base + static_cast<size_t>(j) * gate_row_bytes;
            const uint8_t* g1 = g0 + gate_row_bytes;
            const uint8_t* g2 = g1 + gate_row_bytes;
            const uint8_t* g3 = g2 + gate_row_bytes;
            const uint8_t* u0 = exp_up_base + static_cast<size_t>(j) * up_row_bytes;
            const uint8_t* u1 = u0 + up_row_bytes;
            const uint8_t* u2 = u1 + up_row_bytes;
            const uint8_t* u3 = u2 + up_row_bytes;
            moe_packed_cpu::RowPrefetch pf;
            if (j + 8 <= ch_end) {
              pf.p0 = g0 + 4 * gate_row_bytes;
              pf.p1 = u0 + 4 * up_row_bytes;
              pf.bytes = static_cast<int>(4 * gate_row_bytes);
            }
            if (R == 1) {
              float out8[8];
              VecDotRow8xQ8BestCpu(gate_type, g0, g1, g2, g3, u0, u1, u2, u3, x_q8_ptrs[0], hidden_size, out8, &pf);
              for (int k_c = 0; k_c < 4; ++k_c) {
                gate_tile[0][loc_j + k_c] = out8[k_c];
                up_tile[0][loc_j + k_c] = out8[4 + k_c];
              }
            } else {
              float out8_a[8], out8_b[8];
              VecDotRow8xQ8Batch2BestCpu(gate_type, g0, g1, g2, g3, u0, u1, u2, u3,
                                         x_q8_ptrs[0], x_q8_ptrs[1], hidden_size, out8_a, out8_b, &pf);
              for (int k_c = 0; k_c < 4; ++k_c) {
                gate_tile[0][loc_j + k_c] = out8_a[k_c];
                up_tile[0][loc_j + k_c] = out8_a[4 + k_c];
                gate_tile[1][loc_j + k_c] = out8_b[k_c];
                up_tile[1][loc_j + k_c] = out8_b[4 + k_c];
              }
            }
          }
        }
#endif
        for (; j + 2 <= ch_end; j += 2) {
          const int loc_j = j - ch_start;
          const uint8_t* g_row0 = exp_gate_base + static_cast<size_t>(j) * gate_row_bytes;
          const uint8_t* u_row0 = exp_up_base + static_cast<size_t>(j) * up_row_bytes;
          const uint8_t* g_row1 = g_row0 + gate_row_bytes;
          const uint8_t* u_row1 = u_row0 + up_row_bytes;
          int r = 0;
          for (; r + 4 <= R; r += 4) {
            float g2_a[2], u2_a[2], g2_b[2], u2_b[2], g2_c[2], u2_c[2], g2_d[2], u2_d[2];
#if ORT_MOE_PACKED_CPU_X86_64
            VecDotGateUpRow2xQ8Batch4BestCpu(
                gate_type, g_row0, g_row1, up_type, u_row0, u_row1,
                x_q8_ptrs[r + 0], x_q8_ptrs[r + 1], x_q8_ptrs[r + 2], x_q8_ptrs[r + 3],
                hidden_size, g2_a, u2_a, g2_b, u2_b, g2_c, u2_c, g2_d, u2_d);
#else
            gguf_quant::VecDotGgufGateUpRow2xQ8Batch4Cpu(
                gate_type, g_row0, g_row1, up_type, u_row0, u_row1,
                x_q8_ptrs[r + 0], x_q8_ptrs[r + 1], x_q8_ptrs[r + 2], x_q8_ptrs[r + 3],
                hidden_size, g2_a, u2_a, g2_b, u2_b, g2_c, u2_c, g2_d, u2_d);
#endif
            gate_tile[r + 0][loc_j + 0] = g2_a[0];
            gate_tile[r + 0][loc_j + 1] = g2_a[1];
            up_tile[r + 0][loc_j + 0] = u2_a[0];
            up_tile[r + 0][loc_j + 1] = u2_a[1];
            gate_tile[r + 1][loc_j + 0] = g2_b[0];
            gate_tile[r + 1][loc_j + 1] = g2_b[1];
            up_tile[r + 1][loc_j + 0] = u2_b[0];
            up_tile[r + 1][loc_j + 1] = u2_b[1];
            gate_tile[r + 2][loc_j + 0] = g2_c[0];
            gate_tile[r + 2][loc_j + 1] = g2_c[1];
            up_tile[r + 2][loc_j + 0] = u2_c[0];
            up_tile[r + 2][loc_j + 1] = u2_c[1];
            gate_tile[r + 3][loc_j + 0] = g2_d[0];
            gate_tile[r + 3][loc_j + 1] = g2_d[1];
            up_tile[r + 3][loc_j + 0] = u2_d[0];
            up_tile[r + 3][loc_j + 1] = u2_d[1];
          }
          for (; r + 2 <= R; r += 2) {
            float g2_a[2], u2_a[2], g2_b[2], u2_b[2];
#if ORT_MOE_PACKED_CPU_X86_64
            VecDotGateUpRow2xQ8Batch2BestCpu(
                gate_type, g_row0, g_row1, up_type, u_row0, u_row1,
                x_q8_ptrs[r + 0], x_q8_ptrs[r + 1], hidden_size, g2_a, u2_a, g2_b, u2_b);
#else
            gguf_quant::VecDotGgufGateUpRow2xQ8Batch2Cpu(
                gate_type, g_row0, g_row1, up_type, u_row0, u_row1,
                x_q8_ptrs[r + 0], x_q8_ptrs[r + 1], hidden_size, g2_a, u2_a, g2_b, u2_b);
#endif
            gate_tile[r + 0][loc_j + 0] = g2_a[0];
            gate_tile[r + 0][loc_j + 1] = g2_a[1];
            up_tile[r + 0][loc_j + 0] = u2_a[0];
            up_tile[r + 0][loc_j + 1] = u2_a[1];
            gate_tile[r + 1][loc_j + 0] = g2_b[0];
            gate_tile[r + 1][loc_j + 1] = g2_b[1];
            up_tile[r + 1][loc_j + 0] = u2_b[0];
            up_tile[r + 1][loc_j + 1] = u2_b[1];
          }
          for (; r < R; ++r) {
            float g2[2], u2[2];
#if ORT_MOE_PACKED_CPU_X86_64
            VecDotGateUpRow2xQ8BestCpu(
                gate_type, g_row0, g_row1, up_type, u_row0, u_row1, x_q8_ptrs[r], hidden_size, g2, u2);
#else
            gguf_quant::VecDotGgufGateUpRow2xQ8Cpu(
                gate_type, g_row0, g_row1, up_type, u_row0, u_row1, x_q8_ptrs[r], hidden_size, g2, u2);
#endif
            gate_tile[r][loc_j + 0] = g2[0];
            gate_tile[r][loc_j + 1] = g2[1];
            up_tile[r][loc_j + 0] = u2[0];
            up_tile[r][loc_j + 1] = u2[1];
          }
        }
        for (int r = 0; r < R; ++r) {
          float* dst_inter = group_inter + static_cast<size_t>(r) * inter_size + ch_start;
#if ORT_MOE_PACKED_CPU_X86_64
          if (use_avx512_swiglu) {
            moe_packed_cpu::SwiGLURoundActAvx512(gate_tile[r], up_tile[r], is_bf16, tile_ch, dst_inter);
          } else
#endif
          {
            for (int k_ch = 0; k_ch < tile_ch; ++k_ch) {
              const float gv = RoundToActivationType(gate_tile[r][k_ch], is_bf16);
              const float uv = RoundToActivationType(up_tile[r][k_ch], is_bf16);
              dst_inter[k_ch] = RoundToActivationType(uv * (gv / (1.0f + std::exp(-gv))), is_bf16);
            }
          }
          if ((tile_ch % 32) == 0) {
            gguf_quant::GgufQ8Block* group_inter_q8 =
                inter_q8_buf.data() + static_cast<size_t>(group_route_base[g]) * q8_blocks_per_inter;
            const int q8_base = ch_start / 32;
#if ORT_MOE_PACKED_CPU_X86_64
            QuantizeRowQ8BestCpu(
                dst_inter, tile_ch,
                group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter + q8_base);
#else
            gguf_quant::QuantizeRowQ8Cpu(
                dst_inter, tile_ch,
                group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter + q8_base);
#endif
          }
        }
        return;
      }
      const float* x_ptrs[kMoEPackedMaxDecodeRows];
      for (int r = 0; r < R; ++r) {
        x_ptrs[r] = x_f32_buf.data() + static_cast<size_t>(groups[g].token_rows[r]) * kMoEPackedMaxHiddenSize;
      }
      const float gu_sc = host_gate_up_scales.empty() ? 1.0f : host_gate_up_scales[static_cast<size_t>(exp)];
      auto eval_fc1_scalar = [&](float gd, float ud) -> float {
        const float gv = RoundToActivationType(gd * gu_sc, is_bf16);
        const float uv = RoundToActivationType(ud * gu_sc, is_bf16);
        float act = 0.0f;
        if (situ_activation) {
          const float sig = 1.0f / (1.0f + std::exp(-gv));
          const float g_act = (situ_beta * std::tanh(gv / situ_beta)) * sig;
          const float u_act = (situ_linear_beta > 0.0f) ? (situ_linear_beta * std::tanh(uv / situ_linear_beta)) : uv;
          act = g_act * u_act;
        } else {
          act = uv * (gv / (1.0f + std::exp(-gv)));
        }
        return RoundToActivationType(act, is_bf16);
      };
      const int tile_len = ch_end - ch_start;
      alignas(32) float tile_g[kMoEPackedMaxDecodeRows][kFc1TileCh];
      alignas(32) float tile_u[kMoEPackedMaxDecodeRows][kFc1TileCh];
      int j = ch_start;
      for (; j + 2 <= ch_end; j += 2) {
        const uint8_t* g_row0 = exp_gate_base + static_cast<size_t>(j) * gate_row_bytes;
        const uint8_t* u_row0 = exp_up_base + static_cast<size_t>(j) * up_row_bytes;
        const uint8_t* g_row1 = g_row0 + gate_row_bytes;
        const uint8_t* u_row1 = u_row0 + up_row_bytes;
        float g_dots0[kMoEPackedMaxDecodeRows];
        float u_dots0[kMoEPackedMaxDecodeRows];
        float g_dots1[kMoEPackedMaxDecodeRows];
        float u_dots1[kMoEPackedMaxDecodeRows];
        GgufDualDot2ChCpu(g_row0, u_row0, g_row1, u_row1, gate_type, up_type, hidden_size, x_ptrs, R,
                          g_dots0, u_dots0, g_dots1, u_dots1);
        const int tj = j - ch_start;
        for (int r = 0; r < R; ++r) {
          tile_g[r][tj + 0] = g_dots0[r];
          tile_u[r][tj + 0] = u_dots0[r];
          tile_g[r][tj + 1] = g_dots1[r];
          tile_u[r][tj + 1] = u_dots1[r];
        }
      }
      for (; j < ch_end; ++j) {
        const uint8_t* g_row = exp_gate_base + static_cast<size_t>(j) * gate_row_bytes;
        const uint8_t* u_row = exp_up_base + static_cast<size_t>(j) * up_row_bytes;
        float g_dots[kMoEPackedMaxDecodeRows];
        float u_dots[kMoEPackedMaxDecodeRows];
        GgufDualDotRowCpu(g_row, u_row, gate_type, up_type, hidden_size, x_ptrs, R, g_dots, u_dots);
        const int tj = j - ch_start;
        for (int r = 0; r < R; ++r) {
          tile_g[r][tj] = g_dots[r];
          tile_u[r][tj] = u_dots[r];
        }
      }
      for (int r = 0; r < R; ++r) {
        float* dst_inter = group_inter + static_cast<size_t>(r) * inter_size + ch_start;
#if ORT_MOE_PACKED_CPU_X86_64
        if (is_bf16 && UseAvx2CpuKernels()) {
          moe_packed_cpu::ApplyFc1ActBf16Avx2(
              tile_g[r], tile_u[r], dst_inter, tile_len, gu_sc, situ_activation, situ_beta, situ_linear_beta);
          continue;
        }
#endif
        for (int tj = 0; tj < tile_len; ++tj) {
          dst_inter[tj] = eval_fc1_scalar(tile_g[r][tj], tile_u[r][tj]);
        }
      }
    }
  });
  const auto t_fc1 = std::chrono::steady_clock::now();

  // 4. Pass 2: Parallel FC2 partitioned by 32-column output slices across all cold groups (lock-free, L1-resident inter_buf)
  MoEPackedParallelPool::Instance().ParallelFor(cpu_threads, total_fc2_tasks, [&](int task_idx) {
    const int col_start = task_idx * kFc2TileCols;
    const int col_end = std::min(hidden_size, col_start + kFc2TileCols);
    const int col_cnt = col_end - col_start;

    float acc_out[kMoEPackedMaxDecodeRows][kFc2TileCols];
#if ORT_MOE_PACKED_CPU_X86_64
    float avx2_dots[kMoEPackedMaxDecodeRows][kFc2TileCols];
#endif
    for (int r = 0; r < nrows; ++r) {
      for (int c = 0; c < col_cnt; ++c) acc_out[r][c] = 0.0f;
    }
    for (int g = 0; g < num_groups; ++g) {
      const int exp = groups[g].expert;
      const int R = groups[g].count;
      const uint8_t* exp_down_base = ColdDownPtr(exp);
      if (use_q8_dot && (inter_size % 32) == 0) {
        const gguf_quant::GgufQ8Block* group_inter_q8 =
            inter_q8_buf.data() + static_cast<size_t>(group_route_base[g]) * q8_blocks_per_inter;
        int c = 0;
#if ORT_MOE_PACKED_CPU_X86_64
        if (R == 1 || R == 2) {
          for (; c + 8 <= col_cnt; c += 8) {
            const size_t base_idx = static_cast<size_t>(col_start + c);
            const uint8_t* r0 = exp_down_base + (base_idx + 0) * down_row_bytes;
            const uint8_t* r1 = r0 + down_row_bytes;
            const uint8_t* r2 = r1 + down_row_bytes;
            const uint8_t* r3 = r2 + down_row_bytes;
            const uint8_t* r4 = r3 + down_row_bytes;
            const uint8_t* r5 = r4 + down_row_bytes;
            const uint8_t* r6 = r5 + down_row_bytes;
            const uint8_t* r7 = r6 + down_row_bytes;
            moe_packed_cpu::RowPrefetch pf;
            pf.bytes = static_cast<int>(8 * down_row_bytes);
            if (c + 16 <= col_cnt) {
              pf.p0 = r0 + 8 * down_row_bytes;
            } else if (g + 1 < num_groups) {
              pf.p0 = ColdDownPtr(groups[g + 1].expert) + static_cast<size_t>(col_start) * down_row_bytes;
            }
            if (R == 1) {
              float out8[8];
              VecDotRow8xQ8BestCpu(down_type, r0, r1, r2, r3, r4, r5, r6, r7,
                                   group_inter_q8, inter_size, out8, &pf);
              const int trow = groups[g].token_rows[0];
              const float sc = groups[g].scales[0];
              for (int k_c = 0; k_c < 8; ++k_c) {
                acc_out[trow][c + k_c] += sc * RoundToActivationType(out8[k_c], is_bf16);
              }
            } else {
              float out8_a[8], out8_b[8];
              VecDotRow8xQ8Batch2BestCpu(down_type, r0, r1, r2, r3, r4, r5, r6, r7,
                                         group_inter_q8, group_inter_q8 + q8_blocks_per_inter,
                                         inter_size, out8_a, out8_b, &pf);
              const int trow_a = groups[g].token_rows[0];
              const int trow_b = groups[g].token_rows[1];
              const float sc_a = groups[g].scales[0];
              const float sc_b = groups[g].scales[1];
              for (int k_c = 0; k_c < 8; ++k_c) {
                acc_out[trow_a][c + k_c] += sc_a * RoundToActivationType(out8_a[k_c], is_bf16);
                acc_out[trow_b][c + k_c] += sc_b * RoundToActivationType(out8_b[k_c], is_bf16);
              }
            }
          }
        }
#endif
        for (; c + 4 <= col_cnt; c += 4) {
          const size_t base_idx = static_cast<size_t>(col_start + c);
          const uint8_t* r0 = exp_down_base + (base_idx + 0) * down_row_bytes;
          const uint8_t* r1 = exp_down_base + (base_idx + 1) * down_row_bytes;
          const uint8_t* r2 = exp_down_base + (base_idx + 2) * down_row_bytes;
          const uint8_t* r3 = exp_down_base + (base_idx + 3) * down_row_bytes;
          int r = 0;
          for (; r + 4 <= R; r += 4) {
            float out4_a[4], out4_b[4], out4_c[4], out4_d[4];
#if ORT_MOE_PACKED_CPU_X86_64
            VecDotRow4xQ8Batch4BestCpu(
                down_type, r0, r1, r2, r3,
                group_inter_q8 + static_cast<size_t>(r + 0) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 1) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 2) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 3) * q8_blocks_per_inter,
                inter_size, out4_a, out4_b, out4_c, out4_d);
#else
            gguf_quant::VecDotGgufRow4xQ8Batch4Cpu(
                down_type, r0, r1, r2, r3,
                group_inter_q8 + static_cast<size_t>(r + 0) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 1) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 2) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 3) * q8_blocks_per_inter,
                inter_size, out4_a, out4_b, out4_c, out4_d);
#endif
            const float* out4_arr[4] = {out4_a, out4_b, out4_c, out4_d};
            for (int sub_r = 0; sub_r < 4; ++sub_r) {
              const int trow = groups[g].token_rows[r + sub_r];
              const float sc = groups[g].scales[r + sub_r];
              for (int k_c = 0; k_c < 4; ++k_c) {
                acc_out[trow][c + k_c] += sc * RoundToActivationType(out4_arr[sub_r][k_c], is_bf16);
              }
            }
          }
          for (; r + 2 <= R; r += 2) {
            float out4_a[4], out4_b[4];
#if ORT_MOE_PACKED_CPU_X86_64
            VecDotRow4xQ8Batch2BestCpu(
                down_type, r0, r1, r2, r3,
                group_inter_q8 + static_cast<size_t>(r + 0) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 1) * q8_blocks_per_inter,
                inter_size, out4_a, out4_b);
#else
            gguf_quant::VecDotGgufRow4xQ8Batch2Cpu(
                down_type, r0, r1, r2, r3,
                group_inter_q8 + static_cast<size_t>(r + 0) * q8_blocks_per_inter,
                group_inter_q8 + static_cast<size_t>(r + 1) * q8_blocks_per_inter,
                inter_size, out4_a, out4_b);
#endif
            const int trow_a = groups[g].token_rows[r + 0];
            const int trow_b = groups[g].token_rows[r + 1];
            const float sc_a = groups[g].scales[r + 0];
            const float sc_b = groups[g].scales[r + 1];
            for (int k_c = 0; k_c < 4; ++k_c) {
              acc_out[trow_a][c + k_c] += sc_a * RoundToActivationType(out4_a[k_c], is_bf16);
              acc_out[trow_b][c + k_c] += sc_b * RoundToActivationType(out4_b[k_c], is_bf16);
            }
          }
          for (; r < R; ++r) {
            float out4[4];
#if ORT_MOE_PACKED_CPU_X86_64
            VecDotRow4xQ8BestCpu(
                down_type, r0, r1, r2, r3,
                group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter,
                inter_size, out4);
#else
            gguf_quant::VecDotGgufRow4xQ8Cpu(
                down_type, r0, r1, r2, r3,
                group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter,
                inter_size, out4);
#endif
            const int trow = groups[g].token_rows[r];
            const float sc = groups[g].scales[r];
            for (int k_c = 0; k_c < 4; ++k_c) {
              acc_out[trow][c + k_c] += sc * RoundToActivationType(out4[k_c], is_bf16);
            }
          }
        }
        for (; c < col_cnt; ++c) {
          const uint8_t* d_row = exp_down_base + static_cast<size_t>(col_start + c) * down_row_bytes;
          for (int r = 0; r < R; ++r) {
#if ORT_MOE_PACKED_CPU_X86_64
            const float raw_dv = VecDotRowQ8BestCpu(
                down_type, d_row, group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter, inter_size);
#else
            const float raw_dv = gguf_quant::VecDotGgufRowQ8Cpu(
                down_type, d_row, group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter, inter_size);
#endif
            const float dv = RoundToActivationType(raw_dv, is_bf16);
            acc_out[groups[g].token_rows[r]][c] += groups[g].scales[r] * dv;
          }
        }
        continue;
      }
      const float* inter_ptrs[kMoEPackedMaxDecodeRows];
      const float* group_inter = inter_buf.data() + static_cast<size_t>(group_route_base[g]) * inter_size;
      for (int r = 0; r < R; ++r) {
        inter_ptrs[r] = group_inter + static_cast<size_t>(r) * inter_size;
      }
      const float dn_sc = host_down_scales.empty() ? 1.0f : host_down_scales[static_cast<size_t>(exp)];
      int c = 0;
#if ORT_MOE_PACKED_CPU_X86_64
      if (use_avx2) {
        const uint8_t* dr0 = exp_down_base + static_cast<size_t>(col_start) * down_row_bytes;
        c = moe_packed_cpu::GgufDotRowsBy4Avx2(dr0, down_row_bytes, col_cnt, down_type, inter_size, inter_ptrs, R,
                                               &avx2_dots[0][0], kFc2TileCols);
        for (int r = 0; r < R; ++r) {
          const int trow = groups[g].token_rows[r];
          const float sc = groups[g].scales[r];
          for (int j = 0; j < c; ++j) {
            acc_out[trow][j] += sc * RoundToActivationType(avx2_dots[r][j] * dn_sc, is_bf16);
          }
        }
      }
#endif
      for (; c < col_cnt; ++c) {
        const int col = col_start + c;
        const uint8_t* d_row = exp_down_base + static_cast<size_t>(col) * down_row_bytes;
        float d_dots[kMoEPackedMaxDecodeRows];
        GgufDotRowCpu(d_row, down_type, inter_size, inter_ptrs, R, d_dots);
        for (int r = 0; r < R; ++r) {
          const float dv = RoundToActivationType(d_dots[r] * dn_sc, is_bf16);
          acc_out[groups[g].token_rows[r]][c] += groups[g].scales[r] * dv;
        }
      }
    }
    for (int r = 0; r < nrows; ++r) {
      float* dst = h_decode_pinned->host_cold_output + static_cast<size_t>(r) * hidden_size + col_start;
      std::memcpy(dst, acc_out[r], static_cast<size_t>(col_cnt) * sizeof(float));
    }
  });
  const auto t_fc2 = std::chrono::steady_clock::now();
  if (!fused_out.empty()) {
    uint64_t mismatches = 0;
    const float* passes_out = h_decode_pinned->host_cold_output;
    for (size_t i = 0; i < fused_out.size(); ++i) {
      mismatches += std::memcmp(&fused_out[i], &passes_out[i], sizeof(float)) != 0;
    }
    decode_verify_calls.fetch_add(1, std::memory_order_relaxed);
    decode_verify_mismatches.fetch_add(mismatches, std::memory_order_relaxed);
  }

  decode_prep_us.fetch_add(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_prep - t0).count()),
      std::memory_order_relaxed);
  decode_fc1_us.fetch_add(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_fc1 - t_prep).count()),
      std::memory_order_relaxed);
  decode_fc2_us.fetch_add(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_fc2 - t_fc1).count()),
      std::memory_order_relaxed);
  decode_cpu_us.fetch_add(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t_fc2 - t0).count()),
      std::memory_order_relaxed);
}

// The EXL3 cold experts of one decode call as one pool job of dependent work items, without a barrier between the
// projections: a stalled item (a page fault on the mapped weights, a preempted worker) delays only its own expert
// instead of every worker at each of the former phase barriers. Items are claimed in this order:
//   * per expert g: rotate the gate and up inputs, then its 2 x inter_size/128 gate/up output blocks; the worker that
//     finishes the last block applies the activation, rotates the result for the down projection and publishes g;
//   * per published expert: its hidden_size/128 down output blocks, each written per route;
//   * per down output block: once every expert has written it, the last writer sums the routes in expert order.
// Outputs do not depend on the thread count or on which worker runs which item.
int64_t MoEPackedOffloadState::RunColdDecodeExl3(const MoEPackedColdGroup* groups, int num_groups,
                                                 const int* group_route_base, int nrows) {
  namespace trellis = moe_packed_trellis_cpu;
  constexpr int kRows = kMoEPackedMaxDecodeRows;
  const auto t_start = std::chrono::steady_clock::now();
  if (num_groups <= 0) return 0;
  const int fc1_blocks = inter_size / 128;
  const int fc2_blocks = hidden_size / 128;
  // relu2 experts have a single FC1 projection (gate); swiglu/situ experts have gate and up.
  const int n_proj = relu_squared ? 1 : 2;
  const int fc1_items_per_group = n_proj * (1 + fc1_blocks);
#if ORT_MOE_PACKED_CPU_X86_64
  const bool relu2_use_avx512 = relu_squared && UseAvx512VnniCpuKernels();
#endif
  const int total_fc1_items = num_groups * fc1_items_per_group;
  const int total_fc2_items = num_groups * fc2_blocks;
  const int total_routes = group_route_base[num_groups - 1] + groups[num_groups - 1].count;
  const size_t gu_region = static_cast<size_t>(total_routes) * hidden_size;
  const size_t act_region = static_cast<size_t>(total_routes) * inter_size;
  const size_t needed = 3 * gu_region + 3 * act_region;
  if (exl3_rot_buf.size() < needed) exl3_rot_buf.resize(needed);
  float* rot_gate = exl3_rot_buf.data();
  float* rot_up = rot_gate + gu_region;
  float* down_out = rot_up + gu_region;
  float* gate_y = down_out + gu_region;
  float* up_y = gate_y + act_region;
  float* rot_down = up_y + act_region;

  // The INT8 paths of MatBlock read the rotated inputs as INT8. Quantize each rotated input once, when it is rotated,
  // instead of again in each of its output blocks. Layout per projection (gate, up, down): codes [route, k], block
  // scales and code sums [route, k / 128], row sums [route].
  const size_t gu_blocks = static_cast<size_t>(total_routes) * (hidden_size / 128);
  const size_t dn_blocks = static_cast<size_t>(total_routes) * (inter_size / 128);
  if (exl3_q_buf.size() < 2 * gu_region + act_region) exl3_q_buf.resize(2 * gu_region + act_region);
  if (exl3_qisum_buf.size() < 2 * gu_blocks + dn_blocks) exl3_qisum_buf.resize(2 * gu_blocks + dn_blocks);
  const size_t qscale_needed = 2 * gu_blocks + dn_blocks + 3 * static_cast<size_t>(total_routes);
  if (exl3_qscale_buf.size() < qscale_needed) exl3_qscale_buf.resize(qscale_needed);
  struct QuantRegion {
    int8_t* q;
    float* scale;
    int32_t* isum;
    float* xsum;
    int k;
  };
  const QuantRegion quant_regions[3] = {
      {exl3_q_buf.data(), exl3_qscale_buf.data(), exl3_qisum_buf.data(),
       exl3_qscale_buf.data() + 2 * gu_blocks + dn_blocks, hidden_size},
      {exl3_q_buf.data() + gu_region, exl3_qscale_buf.data() + gu_blocks, exl3_qisum_buf.data() + gu_blocks,
       exl3_qscale_buf.data() + 2 * gu_blocks + dn_blocks + total_routes, hidden_size},
      {exl3_q_buf.data() + 2 * gu_region, exl3_qscale_buf.data() + 2 * gu_blocks,
       exl3_qisum_buf.data() + 2 * gu_blocks, exl3_qscale_buf.data() + 2 * gu_blocks + dn_blocks + 2 * total_routes,
       inter_size},
  };
  // Quantizes the R rotated rows of projection proj (0 gate, 1 up, 2 down) that start at route base, when MatBlock
  // reads that projection as INT8.
  const auto quantize_rotated = [&](int proj, int type, const float* rotated, int base, int R) {
    if (!trellis::MatBlockUsesInt8(type, R, exl3_cpu_int8)) return;
    const QuantRegion& qr = quant_regions[proj];
    const size_t blocks = static_cast<size_t>(base) * (qr.k / 128);
    trellis::QuantizeRows(rotated, R, qr.k, qr.q + static_cast<size_t>(base) * qr.k, qr.scale + blocks,
                          qr.isum + blocks, qr.xsum + base);
  };
  const auto quantized_rows = [&](int proj, int type, int base, int R) -> trellis::QuantizedRows {
    if (!trellis::MatBlockUsesInt8(type, R, exl3_cpu_int8)) return {};
    const QuantRegion& qr = quant_regions[proj];
    const size_t blocks = static_cast<size_t>(base) * (qr.k / 128);
    return {qr.q + static_cast<size_t>(base) * qr.k, qr.scale + blocks, qr.isum + blocks, qr.xsum + base};
  };

  struct alignas(64) GroupState {
    std::atomic<int> rotated[2];
    std::atomic<int> fc1_left;
  };
  struct alignas(64) Counter {
    std::atomic<int> v{0};
  };
  std::vector<GroupState> state(static_cast<size_t>(num_groups));
  for (GroupState& s : state) {
    s.rotated[0].store(0, std::memory_order_relaxed);
    s.rotated[1].store(0, std::memory_order_relaxed);
    s.fc1_left.store(n_proj * fc1_blocks, std::memory_order_relaxed);
  }
  std::vector<int> ready_group(static_cast<size_t>(num_groups));
  std::unique_ptr<std::atomic<int>[]> ready_flag(new std::atomic<int>[num_groups]);
  std::unique_ptr<std::atomic<int>[]> col_left(new std::atomic<int>[fc2_blocks]);
  for (int g = 0; g < num_groups; ++g) ready_flag[g].store(0, std::memory_order_relaxed);
  for (int ob = 0; ob < fc2_blocks; ++ob) col_left[ob].store(num_groups, std::memory_order_relaxed);
  Counter fc1_next, fc2_next, publish_next, cols_done;
  std::atomic<int64_t> fc1_end_us{0};
  const auto spin = [] {
#if ORT_MOE_PACKED_CPU_X86_64
    _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__) && defined(__GNUC__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
  };

  const auto activate_and_publish = [&](int g) {
    const int R = groups[g].count;
    const float* xs[kRows];
    for (int r = 0; r < R; ++r) {
      const size_t row = static_cast<size_t>(group_route_base[g] + r) * inter_size;
      float* dst = inter_buf.data() + row;
      xs[r] = dst;
#if ORT_MOE_PACKED_CPU_X86_64
      if (relu2_use_avx512) {
        moe_packed_cpu::Relu2SoftcapRoundActAvx512(gate_y + row, is_bf16, inter_size, relu2_softcap, dst);
        continue;
      }
#endif
      for (int o = 0; o < inter_size; ++o) {
        const float gv = gate_y[row + o];
        float act;
        if (relu_squared) {
          // Matches CptcRelu2FromScaled: gate_y already holds the projection rounded to the activation type.
          float gc = relu2_softcap > 0.0f ? relu2_softcap * std::tanh(gv / relu2_softcap) : gv;
          gc = std::max(gc, 0.0f);
          act = gc * gc;
        } else if (situ_activation) {
          const float uv = up_y[row + o];
          const float sig = 1.0f / (1.0f + std::exp(-gv));
          const float g_act = (situ_beta * std::tanh(gv / situ_beta)) * sig;
          const float u_act = (situ_linear_beta > 0.0f) ? (situ_linear_beta * std::tanh(uv / situ_linear_beta)) : uv;
          act = g_act * u_act;
        } else {
          act = up_y[row + o] * (gv / (1.0f + std::exp(-gv)));
        }
        dst[o] = RoundToActivationType(act, is_bf16);
      }
    }
    const int exp = groups[g].expert;
    const int d_type = ExpertDownType(exp);
    trellis::RotateRows(xs, R, ColdDownPtr(exp), d_type, inter_size, hidden_size,
                        rot_down + static_cast<size_t>(group_route_base[g]) * inter_size);
    quantize_rotated(2, d_type, rot_down + static_cast<size_t>(group_route_base[g]) * inter_size,
                     group_route_base[g], R);
    const int slot = publish_next.v.fetch_add(1, std::memory_order_relaxed);
    ready_group[slot] = g;
    ready_flag[slot].store(1, std::memory_order_release);
  };

  const auto run_fc1_item = [&](int item) {
    // Items [0, n_proj * num_groups) rotate the gate (and up) inputs of each expert; the gate/up blocks follow, so a
    // block claimed after them rarely waits for its rotation.
    const int n_rot = n_proj * num_groups;
    const int g = item < n_rot ? item / n_proj : (item - n_rot) / (n_proj * fc1_blocks);
    const int k = item < n_rot ? item % n_proj : n_proj + (item - n_rot) % (n_proj * fc1_blocks);
    const int exp = groups[g].expert;
    const int R = groups[g].count;
    if (k < n_proj) {
      const bool is_up = k == 1;
      const int p_type = is_up ? ExpertUpType(exp) : ExpertGateType(exp);
      const float* xs[kRows];
      for (int r = 0; r < R; ++r) {
        xs[r] = x_f32_buf.data() + static_cast<size_t>(groups[g].token_rows[r]) * kMoEPackedMaxHiddenSize;
      }
      trellis::RotateRows(xs, R, is_up ? ColdUpPtr(exp) : ColdGatePtr(exp), p_type, hidden_size,
                          inter_size,
                          (is_up ? rot_up : rot_gate) + static_cast<size_t>(group_route_base[g]) * hidden_size);
      quantize_rotated(k, p_type,
                       (is_up ? rot_up : rot_gate) + static_cast<size_t>(group_route_base[g]) * hidden_size,
                       group_route_base[g], R);
      state[g].rotated[k].store(1, std::memory_order_release);
      return;
    }
    const int blk = k - n_proj;
    const bool is_up = n_proj == 2 && (blk & 1) != 0;
    const int ob = blk / n_proj;
    const int p_type = is_up ? ExpertUpType(exp) : ExpertGateType(exp);
    while (state[g].rotated[is_up ? 1 : 0].load(std::memory_order_acquire) == 0) spin();
    float y[kRows * 128];
    const trellis::QuantizedRows xq = quantized_rows(is_up ? 1 : 0, p_type, group_route_base[g], R);
    trellis::MatBlock(is_up ? ColdUpPtr(exp) : ColdGatePtr(exp), p_type, hidden_size, inter_size,
                      ob, (is_up ? rot_up : rot_gate) + static_cast<size_t>(group_route_base[g]) * hidden_size, R, y,
                      exl3_cpu_int8, xq.q != nullptr ? &xq : nullptr);
    const float gu_sc = host_gate_up_scales.empty() ? 1.0f : host_gate_up_scales[static_cast<size_t>(exp)];
    float* out = is_up ? up_y : gate_y;
    for (int r = 0; r < R; ++r) {
      float* dst = out + static_cast<size_t>(group_route_base[g] + r) * inter_size + ob * 128;
      for (int o = 0; o < 128; ++o) dst[o] = RoundToActivationType(y[r * 128 + o] * gu_sc, is_bf16);
    }
    if (state[g].fc1_left.fetch_sub(1, std::memory_order_acq_rel) == 1) activate_and_publish(g);
  };

  // Sums block ob of every row over its routes in expert order once all experts have written it.
  const auto reduce_col = [&](int ob) {
    for (int r = 0; r < nrows; ++r) {
      float acc[128] = {};
      for (int g = 0; g < num_groups; ++g) {
        for (int i = 0; i < groups[g].count; ++i) {
          if (groups[g].token_rows[i] != r) continue;
          const float* src = down_out + static_cast<size_t>(group_route_base[g] + i) * hidden_size + ob * 128;
          for (int o = 0; o < 128; ++o) acc[o] += src[o];
        }
      }
      std::memcpy(h_decode_pinned->host_cold_output + static_cast<size_t>(r) * hidden_size + ob * 128, acc,
                  sizeof(acc));
    }
    cols_done.v.fetch_add(1, std::memory_order_acq_rel);
  };

  const auto run_fc2_item = [&](int item) {
    const int slot = item / fc2_blocks;
    const int ob = item - slot * fc2_blocks;
    const int g = ready_group[slot];
    const int exp = groups[g].expert;
    const int R = groups[g].count;
    float y[kRows * 128];
    const int d_type = ExpertDownType(exp);
    const trellis::QuantizedRows xq = quantized_rows(2, d_type, group_route_base[g], R);
    trellis::MatBlock(ColdDownPtr(exp), d_type, inter_size, hidden_size, ob,
                      rot_down + static_cast<size_t>(group_route_base[g]) * inter_size, R, y, exl3_cpu_int8,
                      xq.q != nullptr ? &xq : nullptr);
    const float dn_sc = host_down_scales.empty() ? 1.0f : host_down_scales[static_cast<size_t>(exp)];
    for (int r = 0; r < R; ++r) {
      float* dst = down_out + static_cast<size_t>(group_route_base[g] + r) * hidden_size + ob * 128;
      const float sc = groups[g].scales[r];
      for (int o = 0; o < 128; ++o) dst[o] = sc * RoundToActivationType(y[r * 128 + o] * dn_sc, is_bf16);
    }
    if (col_left[ob].fetch_sub(1, std::memory_order_acq_rel) == 1) reduce_col(ob);
  };

  // Claims a down item only when its expert is published, so a claimed item never waits.
  const auto try_claim_fc2 = [&](int* item) {
    int i = fc2_next.v.load(std::memory_order_relaxed);
    while (i < total_fc2_items) {
      if (ready_flag[i / fc2_blocks].load(std::memory_order_acquire) == 0) return false;
      if (fc2_next.v.compare_exchange_weak(i, i + 1, std::memory_order_acq_rel)) {
        *item = i;
        return true;
      }
    }
    return false;
  };

  std::atomic<int> fc1_done{0};
  const auto worker = [&](int) {
    for (;;) {
      int item;
      if (try_claim_fc2(&item)) {
        run_fc2_item(item);
        continue;
      }
      if (fc1_next.v.load(std::memory_order_relaxed) < total_fc1_items) {
        item = fc1_next.v.fetch_add(1, std::memory_order_relaxed);
        if (item < total_fc1_items) {
          run_fc1_item(item);
          if (fc1_done.fetch_add(1, std::memory_order_acq_rel) + 1 == total_fc1_items) {
            fc1_end_us.store(static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                      std::chrono::steady_clock::now() - t_start)
                                                      .count()),
                             std::memory_order_relaxed);
          }
          continue;
        }
      }
      if (fc2_next.v.load(std::memory_order_relaxed) >= total_fc2_items) return;
      spin();
    }
  };
  MoEPackedParallelPool::Instance().ParallelFor(cpu_threads, std::max(1, cpu_threads), worker);
  // Workers leave once every down item is claimed; the job (and the output) is complete once every column is summed.
  while (cols_done.v.load(std::memory_order_acquire) < fc2_blocks) spin();
  return fc1_end_us.load(std::memory_order_relaxed);
}

#if ORT_MOE_PACKED_CPU_X86_64
// RunColdDecodeStep's Q8 computation as one pool job with a lane per participant, bitwise identical to its two passes:
// the same kernel for each expert and routed-row count, the same order over the experts for every output column, and
// the intermediate quantized per 32-value block either way. The passes cut 12 gate/up tiles per expert and 32 down
// tiles, which 15 participants cannot share evenly, and ran the DRAM-bound down rows only after the compute-bound
// gate/up rows. Here gate/up work comes in (expert, 32-channel) items and down work in 16-column items. Every L3 domain
// owns a share of both proportional to its participants and takes other domains' items only when its own run out.
// While it computes gate/up rows, it streams the down rows of its share into its cache.
int64_t MoEPackedOffloadState::RunColdDecodeFusedQ8(const MoEPackedColdGroup* groups, int num_groups,
                                                    const int* group_route_base, int nrows) {
  constexpr int kChunkCh = MoEPackedCpuDomains::kChunkCh;
  constexpr int kFc2Cols = MoEPackedCpuDomains::kItemCols;
  constexpr int kPfUnit = 1024;
  const MoEPackedCpuDomains& doms = MoEPackedCpuDomains::ForThreads(cpu_threads);
  const int num_domains = doms.count;
  const int q8_blocks_per_hidden = hidden_size / 32;
  const int q8_blocks_per_inter = inter_size / 32;
  const bool use_avx512_swiglu = UseAvx512VnniCpuKernels();

  struct alignas(64) DomainWork {
    std::atomic<int> fc1_next{0};
    std::atomic<int> fc2_next{0};
    std::atomic<int> pf_next{0};
    int chunk_begin{0}, chunk_count{0}, fc1_items{0};
    int item_begin{0}, fc2_items{0};
    int col_begin{0};
    size_t seg_bytes{0};
    int units_per_seg{0}, pf_units{0}, pf_quota{0};
  };
  // With ep.cuda.moe_packed_cpu_wide_rows, an expert that three to eight rows of the window route to has its weights
  // decoded once for all of them (gate/up and down), instead of once per two or four rows. Results are unchanged.
  const bool wide_rows = cpu_wide_rows;

  DomainWork work[MoEPackedCpuDomains::kMaxDomains];
  int total_fc1 = 0;
  for (int d = 0; d < num_domains; ++d) {
    DomainWork& w = work[d];
    int chunk_end = 0, item_end = 0;
    doms.Share(d, inter_size, hidden_size, &w.chunk_begin, &chunk_end, &w.item_begin, &item_end);
    w.chunk_count = chunk_end - w.chunk_begin;
    w.fc1_items = w.chunk_count * num_groups;
    w.fc2_items = item_end - w.item_begin;
    w.col_begin = std::min(hidden_size, w.item_begin * kFc2Cols);
    const int col_end = std::min(hidden_size, item_end * kFc2Cols);
    w.seg_bytes = static_cast<size_t>(col_end - w.col_begin) * down_row_bytes;
    w.units_per_seg = static_cast<int>((w.seg_bytes + kPfUnit - 1) / kPfUnit);
    w.pf_units = w.units_per_seg * num_groups;
    // The domain's down rows spread over its gate/up kernel calls (8 per item on the 8-row path).
    const int calls = std::max(1, w.fc1_items * (kChunkCh / 4));
    w.pf_quota = (w.pf_units + calls - 1) / calls;
    total_fc1 += w.fc1_items;
  }
  const int total_routes = group_route_base[num_groups - 1] + groups[num_groups - 1].count;

  // Claims up to `max_units` of a domain's down-row prefetch units, contiguous within one expert's rows.
  const auto claim_prefetch = [&](DomainWork& w, int max_units, moe_packed_cpu::RowPrefetch& pf) {
    int u0 = w.pf_next.load(std::memory_order_relaxed);
    while (u0 < w.pf_units) {
      const int n = std::min(max_units, w.units_per_seg - u0 % w.units_per_seg);
      if (w.pf_next.compare_exchange_weak(u0, u0 + n, std::memory_order_relaxed)) {
        const size_t off = static_cast<size_t>(u0 % w.units_per_seg) * kPfUnit;
        pf.p2 = ColdDownPtr(groups[u0 / w.units_per_seg].expert) + static_cast<size_t>(w.col_begin) * down_row_bytes + off;
        pf.bytes2 = static_cast<int>(std::min(static_cast<size_t>(n) * kPfUnit, w.seg_bytes - off));
        return;
      }
    }
  };
  const auto prefetch_now = [](const moe_packed_cpu::RowPrefetch& pf) {
    for (int off = 0; off < pf.bytes2; off += 64) {
      _mm_prefetch(reinterpret_cast<const char*>(pf.p2) + off, _MM_HINT_T1);
    }
  };

  const auto run_fc1_item = [&](int d, int item, bool prefetch_down) {
    DomainWork& w = work[d];
    const int g = item / w.chunk_count;
    const int ch_start = (w.chunk_begin + item % w.chunk_count) * kChunkCh;
    const int ch_end = ch_start + kChunkCh;
    const int R = groups[g].count;
    const uint8_t* exp_gate_base = ColdGatePtr(groups[g].expert);
    const uint8_t* exp_up_base = ColdUpPtr(groups[g].expert);
    const gguf_quant::GgufQ8Block* x_q8_ptrs[kMoEPackedMaxDecodeRows];
    for (int r = 0; r < R; ++r) {
      x_q8_ptrs[r] = x_q8_buf.data() + static_cast<size_t>(groups[g].token_rows[r]) * q8_blocks_per_hidden;
    }
    float gate_tile[kMoEPackedMaxDecodeRows][kChunkCh];
    float up_tile[kMoEPackedMaxDecodeRows][kChunkCh];
    int j = ch_start;
    if ((R == 1 || R == 2) && gate_type == up_type) {
      for (; j + 4 <= ch_end; j += 4) {
        const int loc_j = j - ch_start;
        const uint8_t* g0 = exp_gate_base + static_cast<size_t>(j) * gate_row_bytes;
        const uint8_t* g1 = g0 + gate_row_bytes;
        const uint8_t* g2 = g1 + gate_row_bytes;
        const uint8_t* g3 = g2 + gate_row_bytes;
        const uint8_t* u0 = exp_up_base + static_cast<size_t>(j) * up_row_bytes;
        const uint8_t* u1 = u0 + up_row_bytes;
        const uint8_t* u2 = u1 + up_row_bytes;
        const uint8_t* u3 = u2 + up_row_bytes;
        moe_packed_cpu::RowPrefetch pf;
        if (j + 8 <= ch_end) {
          pf.p0 = g0 + 4 * gate_row_bytes;
          pf.p1 = u0 + 4 * up_row_bytes;
          pf.bytes = static_cast<int>(4 * gate_row_bytes);
        }
        if (prefetch_down) claim_prefetch(w, w.pf_quota, pf);
        if (R == 1) {
          float out8[8];
          VecDotRow8xQ8BestCpu(gate_type, g0, g1, g2, g3, u0, u1, u2, u3, x_q8_ptrs[0], hidden_size, out8, &pf);
          for (int k_c = 0; k_c < 4; ++k_c) {
            gate_tile[0][loc_j + k_c] = out8[k_c];
            up_tile[0][loc_j + k_c] = out8[4 + k_c];
          }
        } else {
          float out8_a[8], out8_b[8];
          VecDotRow8xQ8Batch2BestCpu(gate_type, g0, g1, g2, g3, u0, u1, u2, u3,
                                     x_q8_ptrs[0], x_q8_ptrs[1], hidden_size, out8_a, out8_b, &pf);
          for (int k_c = 0; k_c < 4; ++k_c) {
            gate_tile[0][loc_j + k_c] = out8_a[k_c];
            up_tile[0][loc_j + k_c] = out8_a[4 + k_c];
            gate_tile[1][loc_j + k_c] = out8_b[k_c];
            up_tile[1][loc_j + k_c] = out8_b[4 + k_c];
          }
        }
      }
    }
    for (; j + 2 <= ch_end; j += 2) {
      const int loc_j = j - ch_start;
      const uint8_t* g_row0 = exp_gate_base + static_cast<size_t>(j) * gate_row_bytes;
      const uint8_t* u_row0 = exp_up_base + static_cast<size_t>(j) * up_row_bytes;
      const uint8_t* g_row1 = g_row0 + gate_row_bytes;
      const uint8_t* u_row1 = u_row0 + up_row_bytes;
      if (prefetch_down) {
        moe_packed_cpu::RowPrefetch pf;
        claim_prefetch(w, w.pf_quota, pf);
        prefetch_now(pf);
      }
      if (wide_rows && R >= 3 && R <= 8 && gate_type == up_type) {
        float o[8][4];
        VecDotRow4xQ8WideBestCpu(gate_type, g_row0, g_row1, u_row0, u_row1, x_q8_ptrs, R, hidden_size, o);
        for (int m = 0; m < R; ++m) {
          gate_tile[m][loc_j + 0] = o[m][0];
          gate_tile[m][loc_j + 1] = o[m][1];
          up_tile[m][loc_j + 0] = o[m][2];
          up_tile[m][loc_j + 1] = o[m][3];
        }
        continue;
      }
      int r = 0;
      for (; r + 4 <= R; r += 4) {
        float g2_a[2], u2_a[2], g2_b[2], u2_b[2], g2_c[2], u2_c[2], g2_d[2], u2_d[2];
        VecDotGateUpRow2xQ8Batch4BestCpu(
            gate_type, g_row0, g_row1, up_type, u_row0, u_row1,
            x_q8_ptrs[r + 0], x_q8_ptrs[r + 1], x_q8_ptrs[r + 2], x_q8_ptrs[r + 3],
            hidden_size, g2_a, u2_a, g2_b, u2_b, g2_c, u2_c, g2_d, u2_d);
        const float* gs[4] = {g2_a, g2_b, g2_c, g2_d};
        const float* us[4] = {u2_a, u2_b, u2_c, u2_d};
        for (int s = 0; s < 4; ++s) {
          gate_tile[r + s][loc_j + 0] = gs[s][0];
          gate_tile[r + s][loc_j + 1] = gs[s][1];
          up_tile[r + s][loc_j + 0] = us[s][0];
          up_tile[r + s][loc_j + 1] = us[s][1];
        }
      }
      for (; r + 2 <= R; r += 2) {
        float g2_a[2], u2_a[2], g2_b[2], u2_b[2];
        VecDotGateUpRow2xQ8Batch2BestCpu(
            gate_type, g_row0, g_row1, up_type, u_row0, u_row1,
            x_q8_ptrs[r + 0], x_q8_ptrs[r + 1], hidden_size, g2_a, u2_a, g2_b, u2_b);
        gate_tile[r + 0][loc_j + 0] = g2_a[0];
        gate_tile[r + 0][loc_j + 1] = g2_a[1];
        up_tile[r + 0][loc_j + 0] = u2_a[0];
        up_tile[r + 0][loc_j + 1] = u2_a[1];
        gate_tile[r + 1][loc_j + 0] = g2_b[0];
        gate_tile[r + 1][loc_j + 1] = g2_b[1];
        up_tile[r + 1][loc_j + 0] = u2_b[0];
        up_tile[r + 1][loc_j + 1] = u2_b[1];
      }
      for (; r < R; ++r) {
        float g2[2], u2[2];
        VecDotGateUpRow2xQ8BestCpu(gate_type, g_row0, g_row1, up_type, u_row0, u_row1, x_q8_ptrs[r], hidden_size,
                                   g2, u2);
        gate_tile[r][loc_j + 0] = g2[0];
        gate_tile[r][loc_j + 1] = g2[1];
        up_tile[r][loc_j + 0] = u2[0];
        up_tile[r][loc_j + 1] = u2[1];
      }
    }
    for (int r = 0; r < R; ++r) {
      alignas(64) float inter[kChunkCh];
      if (use_avx512_swiglu) {
        moe_packed_cpu::SwiGLURoundActAvx512(gate_tile[r], up_tile[r], is_bf16, kChunkCh, inter);
      } else {
        for (int c = 0; c < kChunkCh; ++c) {
          const float gv = RoundToActivationType(gate_tile[r][c], is_bf16);
          const float uv = RoundToActivationType(up_tile[r][c], is_bf16);
          inter[c] = RoundToActivationType(uv * (gv / (1.0f + std::exp(-gv))), is_bf16);
        }
      }
      QuantizeRowQ8BestCpu(inter, kChunkCh,
                           inter_q8_buf.data() + static_cast<size_t>(group_route_base[g] + r) * q8_blocks_per_inter +
                               ch_start / 32);
    }
  };

  const auto run_fc2_item = [&](int d, int item) {
    const int col_start = (work[d].item_begin + item) * kFc2Cols;
    const int col_cnt = std::min(hidden_size, col_start + kFc2Cols) - col_start;
    float acc_out[kMoEPackedMaxDecodeRows][kFc2Cols];
    for (int r = 0; r < nrows; ++r) {
      for (int c = 0; c < col_cnt; ++c) acc_out[r][c] = 0.0f;
    }
    for (int g = 0; g < num_groups; ++g) {
      const int R = groups[g].count;
      const uint8_t* exp_down_base = ColdDownPtr(groups[g].expert);
      const gguf_quant::GgufQ8Block* group_inter_q8 =
          inter_q8_buf.data() + static_cast<size_t>(group_route_base[g]) * q8_blocks_per_inter;
      int c = 0;
      if (R == 1 || R == 2) {
        for (; c + 8 <= col_cnt; c += 8) {
          const uint8_t* r0 = exp_down_base + static_cast<size_t>(col_start + c) * down_row_bytes;
          const uint8_t* r1 = r0 + down_row_bytes;
          const uint8_t* r2 = r1 + down_row_bytes;
          const uint8_t* r3 = r2 + down_row_bytes;
          const uint8_t* r4 = r3 + down_row_bytes;
          const uint8_t* r5 = r4 + down_row_bytes;
          const uint8_t* r6 = r5 + down_row_bytes;
          const uint8_t* r7 = r6 + down_row_bytes;
          moe_packed_cpu::RowPrefetch pf;
          pf.bytes = static_cast<int>(8 * down_row_bytes);
          if (c + 16 <= col_cnt) {
            pf.p0 = r0 + 8 * down_row_bytes;
          } else if (g + 1 < num_groups) {
            pf.p0 = ColdDownPtr(groups[g + 1].expert) + static_cast<size_t>(col_start) * down_row_bytes;
          }
          if (R == 1) {
            float out8[8];
            VecDotRow8xQ8BestCpu(down_type, r0, r1, r2, r3, r4, r5, r6, r7, group_inter_q8, inter_size, out8, &pf);
            const int trow = groups[g].token_rows[0];
            const float sc = groups[g].scales[0];
            for (int k_c = 0; k_c < 8; ++k_c) {
              acc_out[trow][c + k_c] += sc * RoundToActivationType(out8[k_c], is_bf16);
            }
          } else {
            float out8_a[8], out8_b[8];
            VecDotRow8xQ8Batch2BestCpu(down_type, r0, r1, r2, r3, r4, r5, r6, r7, group_inter_q8,
                                       group_inter_q8 + q8_blocks_per_inter, inter_size, out8_a, out8_b, &pf);
            const int trow_a = groups[g].token_rows[0];
            const int trow_b = groups[g].token_rows[1];
            const float sc_a = groups[g].scales[0];
            const float sc_b = groups[g].scales[1];
            for (int k_c = 0; k_c < 8; ++k_c) {
              acc_out[trow_a][c + k_c] += sc_a * RoundToActivationType(out8_a[k_c], is_bf16);
              acc_out[trow_b][c + k_c] += sc_b * RoundToActivationType(out8_b[k_c], is_bf16);
            }
          }
        }
      }
      for (; c + 4 <= col_cnt; c += 4) {
        const uint8_t* r0 = exp_down_base + static_cast<size_t>(col_start + c) * down_row_bytes;
        const uint8_t* r1 = r0 + down_row_bytes;
        const uint8_t* r2 = r1 + down_row_bytes;
        const uint8_t* r3 = r2 + down_row_bytes;
        if (wide_rows && R >= 3 && R <= 8) {
          const gguf_quant::GgufQ8Block* xs[8];
          for (int m = 0; m < R; ++m) xs[m] = group_inter_q8 + static_cast<size_t>(m) * q8_blocks_per_inter;
          float o[8][4];
          VecDotRow4xQ8WideBestCpu(down_type, r0, r1, r2, r3, xs, R, inter_size, o);
          for (int m = 0; m < R; ++m) {
            const int trow = groups[g].token_rows[m];
            const float sc = groups[g].scales[m];
            for (int k_c = 0; k_c < 4; ++k_c) {
              acc_out[trow][c + k_c] += sc * RoundToActivationType(o[m][k_c], is_bf16);
            }
          }
          continue;
        }
        int r = 0;
        for (; r + 4 <= R; r += 4) {
          float out4_a[4], out4_b[4], out4_c[4], out4_d[4];
          VecDotRow4xQ8Batch4BestCpu(
              down_type, r0, r1, r2, r3,
              group_inter_q8 + static_cast<size_t>(r + 0) * q8_blocks_per_inter,
              group_inter_q8 + static_cast<size_t>(r + 1) * q8_blocks_per_inter,
              group_inter_q8 + static_cast<size_t>(r + 2) * q8_blocks_per_inter,
              group_inter_q8 + static_cast<size_t>(r + 3) * q8_blocks_per_inter,
              inter_size, out4_a, out4_b, out4_c, out4_d);
          const float* out4_arr[4] = {out4_a, out4_b, out4_c, out4_d};
          for (int sub_r = 0; sub_r < 4; ++sub_r) {
            const int trow = groups[g].token_rows[r + sub_r];
            const float sc = groups[g].scales[r + sub_r];
            for (int k_c = 0; k_c < 4; ++k_c) {
              acc_out[trow][c + k_c] += sc * RoundToActivationType(out4_arr[sub_r][k_c], is_bf16);
            }
          }
        }
        for (; r + 2 <= R; r += 2) {
          float out4_a[4], out4_b[4];
          VecDotRow4xQ8Batch2BestCpu(
              down_type, r0, r1, r2, r3,
              group_inter_q8 + static_cast<size_t>(r + 0) * q8_blocks_per_inter,
              group_inter_q8 + static_cast<size_t>(r + 1) * q8_blocks_per_inter,
              inter_size, out4_a, out4_b);
          const int trow_a = groups[g].token_rows[r + 0];
          const int trow_b = groups[g].token_rows[r + 1];
          const float sc_a = groups[g].scales[r + 0];
          const float sc_b = groups[g].scales[r + 1];
          for (int k_c = 0; k_c < 4; ++k_c) {
            acc_out[trow_a][c + k_c] += sc_a * RoundToActivationType(out4_a[k_c], is_bf16);
            acc_out[trow_b][c + k_c] += sc_b * RoundToActivationType(out4_b[k_c], is_bf16);
          }
        }
        for (; r < R; ++r) {
          float out4[4];
          VecDotRow4xQ8BestCpu(down_type, r0, r1, r2, r3,
                               group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter, inter_size, out4);
          const int trow = groups[g].token_rows[r];
          const float sc = groups[g].scales[r];
          for (int k_c = 0; k_c < 4; ++k_c) {
            acc_out[trow][c + k_c] += sc * RoundToActivationType(out4[k_c], is_bf16);
          }
        }
      }
      for (; c < col_cnt; ++c) {
        const uint8_t* d_row = exp_down_base + static_cast<size_t>(col_start + c) * down_row_bytes;
        for (int r = 0; r < R; ++r) {
          const float raw_dv = VecDotRowQ8BestCpu(
              down_type, d_row, group_inter_q8 + static_cast<size_t>(r) * q8_blocks_per_inter, inter_size);
          acc_out[groups[g].token_rows[r]][c] += groups[g].scales[r] * RoundToActivationType(raw_dv, is_bf16);
        }
      }
    }
    for (int r = 0; r < nrows; ++r) {
      std::memcpy(h_decode_pinned->host_cold_output + static_cast<size_t>(r) * hidden_size + col_start, acc_out[r],
                  static_cast<size_t>(col_cnt) * sizeof(float));
    }
  };

  std::atomic<int> fc1_done{0};
  std::atomic<int64_t> fc1_end_us{0};
  // ORT_MOE_PACKED_CPU_SLOW_US=N logs, for up to 64 calls that take longer than N us, when each participant started,
  // how many gate/up and down items it ran, and when it finished each phase.
  static const int slow_us = [] {
    int v = 0;
    const std::string s = GetEnvironmentVar("ORT_MOE_PACKED_CPU_SLOW_US");
    if (!s.empty()) static_cast<void>(TryParseStringWithClassicLocale(s, v));
    return v;
  }();
  struct Participant {
    int64_t start_us{-1}, fc1_end_us{-1}, end_us{-1};
    int fc1_items{0}, fc2_items{0}, cpu{-1};
  };
  Participant parts[64];
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc_before{};
  if (slow_us > 0) GetProcessMemoryInfo(GetCurrentProcess(), &pmc_before, sizeof(pmc_before));
#endif
  const auto t_start = std::chrono::steady_clock::now();
  const auto since_start = [&] {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_start).count());
  };
  MoEPackedParallelPool::Instance().ParallelFor(cpu_threads, cpu_threads, [&](int task) {
    Participant* me = slow_us > 0 && task < 64 ? &parts[task] : nullptr;
    if (me) {
      me->start_us = since_start();
#if defined(_WIN32)
      me->cpu = static_cast<int>(GetCurrentProcessorNumber());
#endif
    }
    const int my = doms.Current();
    for (int k = 0; k < num_domains; ++k) {
      const int d = (my + k) % num_domains;
      DomainWork& w = work[d];
      for (int i; (i = w.fc1_next.fetch_add(1, std::memory_order_relaxed)) < w.fc1_items;) {
        run_fc1_item(d, i, d == my);
        if (me) ++me->fc1_items;
        if (fc1_done.fetch_add(1, std::memory_order_acq_rel) + 1 == total_fc1) {
          fc1_end_us.store(static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                    std::chrono::steady_clock::now() - t_start)
                                                    .count()),
                           std::memory_order_relaxed);
        }
      }
    }
    if (me) me->fc1_end_us = since_start();
    // Stream in the rest of this domain's down rows while the last gate/up items finish.
    DomainWork& mine = work[my];
    while (fc1_done.load(std::memory_order_acquire) < total_fc1) {
      moe_packed_cpu::RowPrefetch pf;
      claim_prefetch(mine, 4, pf);
      if (pf.p2 == nullptr) {
        _mm_pause();
      } else {
        prefetch_now(pf);
      }
    }
    for (int k = 0; k < num_domains; ++k) {
      const int d = (my + k) % num_domains;
      DomainWork& w = work[d];
      for (int i; (i = w.fc2_next.fetch_add(1, std::memory_order_relaxed)) < w.fc2_items;) {
        run_fc2_item(d, i);
        if (me) ++me->fc2_items;
      }
    }
    if (me) me->end_us = since_start();
  });
  if (slow_us > 0) {
    static std::atomic<int> logged{0};
    static const int slow_max_routes = [] {
      int v = 1 << 20;
      const std::string s = GetEnvironmentVar("ORT_MOE_PACKED_CPU_SLOW_MAX_ROUTES");
      if (!s.empty()) static_cast<void>(TryParseStringWithClassicLocale(s, v));
      return v;
    }();
    const int64_t total = since_start();
    if (total > slow_us && total_routes <= slow_max_routes && logged.fetch_add(1) < 64) {
      int mapped = 0;
      for (int g = 0; g < num_groups; ++g) mapped += !IsColdPinned(groups[g].expert);
      unsigned long long faults = 0;
#if defined(_WIN32)
      PROCESS_MEMORY_COUNTERS pmc_after{};
      if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc_after, sizeof(pmc_after))) {
        faults = pmc_after.PageFaultCount - pmc_before.PageFaultCount;
      }
#endif
      std::string line = "QMoEOffload slow_call layer=" + std::to_string(layer_index) + " call=" +
                         std::to_string(decode_calls.load(std::memory_order_relaxed)) + " experts=" +
                         std::to_string(num_groups) + " mapped=" + std::to_string(mapped) + " faults=" +
                         std::to_string(faults) + " routes=" + std::to_string(total_routes) + " rows=" +
                         std::to_string(nrows) + " total_us=" +
                         std::to_string(total) + " fc1_end_us=" + std::to_string(fc1_end_us.load()) + " parts=";
      for (int t = 0; t < std::min(cpu_threads, 64); ++t) {
        const Participant& p = parts[t];
        line += " [cpu" + std::to_string(p.cpu) + " s" + std::to_string(p.start_us) + " g" +
                std::to_string(p.fc1_items) + "@" + std::to_string(p.fc1_end_us) + " d" + std::to_string(p.fc2_items) +
                "@" + std::to_string(p.end_us) + "]";
      }
      std::fprintf(stderr, "%s\n", line.c_str());
    }
  }
  return fc1_end_us.load(std::memory_order_relaxed);
}
#endif

#define REGISTER_MOE_PACKED_CUDA(T)                                     \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                        \
      MoEPacked,                                                        \
      kMSDomain, 1,                                                     \
      T,                                                                \
      kCudaExecutionProvider,                                           \
      (*KernelDefBuilder::Create())                                     \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())        \
          .TypeConstraint("TR", {DataTypeImpl::GetTensorType<T>(),      \
                                 DataTypeImpl::GetTensorType<float>()}) \
          .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>()) \
          .TypeConstraint("TS", DataTypeImpl::GetTensorType<float>()),  \
      MoEPacked<T>);

REGISTER_MOE_PACKED_CUDA(MLFloat16)
REGISTER_MOE_PACKED_CUDA(BFloat16)

#undef REGISTER_MOE_PACKED_CUDA

namespace {

struct ParsedVarCptcMeta {
  int32_t num_experts{0};
  int32_t inter_size{0};
  int32_t hidden_size{0};
  std::vector<trellis_quant::CptcVarExpertEntry> gate_entries;
  std::vector<trellis_quant::CptcVarExpertEntry> up_entries;
  std::vector<trellis_quant::CptcVarExpertEntry> down_entries;
  size_t total_slab_bytes{0};
  size_t max_gate_bytes{0};
  size_t max_up_bytes{0};
  size_t max_down_bytes{0};
  size_t max_slot_bytes{0};
};

// For device-resident containers, the header/table prefix is copied on `stream` (ordered after prior work on that
// stream, e.g. ORT's compute stream that produced a dynamic input) and the stream is synchronized before parsing.
// A null stream uses a legacy synchronous cudaMemcpy, which is only used for constant initializers.
Status ParseOneVarCptcTensor(const Tensor& t, trellis_quant::CptcVarHeader& out_hdr,
                             std::vector<trellis_quant::CptcVarExpertEntry>& out_entries, cudaStream_t stream) {
  ORT_RETURN_IF_NOT(t.IsDataType<uint8_t>() && t.Shape().NumDimensions() == 1,
                    "MoEPacked CPTC_INT8_VAR weight tensor must be 1D uint8");
  const size_t total_bytes = t.SizeInBytes();
  ORT_RETURN_IF_NOT(total_bytes >= sizeof(trellis_quant::CptcVarHeader),
                    "MoEPacked CPTC_INT8_VAR weight tensor too small for header");
  if (t.Location().device.Type() == OrtDevice::CPU) {
    ORT_RETURN_IF_NOT(
        trellis_quant::ParseCptcVarContainer(static_cast<const uint8_t*>(t.DataRaw()), total_bytes, out_hdr,
                                             out_entries),
        "MoEPacked CPTC_INT8_VAR invalid container header or entries");
    return Status::OK();
  }
  const size_t prefix_bytes =
      std::min(total_bytes, trellis_quant::CptcVarDataStart(trellis_quant::kCptcVarMaxExperts));
  std::vector<uint8_t> hdr_buf(prefix_bytes);
  if (stream != nullptr) {
    ORT_RETURN_IF_ERROR(CUDA_CALL(
        cudaMemcpyAsync(hdr_buf.data(), t.DataRaw(), prefix_bytes, cudaMemcpyDeviceToHost, stream)));
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamSynchronize(stream)));
  } else {
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(hdr_buf.data(), t.DataRaw(), prefix_bytes, cudaMemcpyDeviceToHost)));
  }
  std::memcpy(&out_hdr, hdr_buf.data(), sizeof(trellis_quant::CptcVarHeader));
  ORT_RETURN_IF_NOT(trellis_quant::CptcVarHeaderValid(out_hdr),
                    "MoEPacked CPTC_INT8_VAR invalid device container header");
  const size_t data_start = trellis_quant::CptcVarDataStart(out_hdr.num_experts);
  ORT_RETURN_IF_NOT(total_bytes >= data_start && prefix_bytes >= data_start,
                    "MoEPacked CPTC_INT8_VAR container truncated");
  out_entries.resize(out_hdr.num_experts);
  std::memcpy(out_entries.data(), hdr_buf.data() + sizeof(trellis_quant::CptcVarHeader),
              static_cast<size_t>(out_hdr.num_experts) * sizeof(trellis_quant::CptcVarExpertEntry));
  for (uint32_t e = 0; e < out_hdr.num_experts; ++e) {
    ORT_RETURN_IF_NOT(trellis_quant::CptcVarEntryValid(out_entries[e], out_hdr, data_start, total_bytes),
                      "MoEPacked CPTC_INT8_VAR invalid expert packed_type/bits_code or slab offset/length");
  }
  return Status::OK();
}

// When |no_up| is set (relu2 experts without an up projection), the up table aliases the gate entries with zero
// byte lengths so offload slots, copies, and slab totals never duplicate the gate bank.
Status ParseVarCptcTriple(const Tensor& gate_w, const Tensor& up_w, const Tensor& down_w, ParsedVarCptcMeta& out,
                          cudaStream_t stream = nullptr, bool no_up = false) {
  trellis_quant::CptcVarHeader gh{}, uh{}, dh{};
  ORT_RETURN_IF_ERROR(ParseOneVarCptcTensor(gate_w, gh, out.gate_entries, stream));
  if (no_up) {
    uh = gh;
    out.up_entries = out.gate_entries;
    for (auto& ue : out.up_entries) ue.byte_length = 0;
  } else {
    ORT_RETURN_IF_ERROR(ParseOneVarCptcTensor(up_w, uh, out.up_entries, stream));
  }
  ORT_RETURN_IF_ERROR(ParseOneVarCptcTensor(down_w, dh, out.down_entries, stream));
  ORT_RETURN_IF_NOT(gh.num_experts == uh.num_experts && gh.num_experts == dh.num_experts &&
                        gh.out_dim == uh.out_dim && gh.in_dim == uh.in_dim &&
                        dh.in_dim == gh.out_dim && dh.out_dim == gh.in_dim &&
                        gh.in_dim <= static_cast<uint32_t>(kMoEPackedMaxHiddenSize) &&
                        gh.out_dim <= static_cast<uint32_t>(kMoEPackedMaxHiddenSize),
                    "MoEPacked CPTC_INT8_VAR gate/up/down container dimensions mismatch");
  out.num_experts = static_cast<int32_t>(gh.num_experts);
  out.inter_size = static_cast<int32_t>(gh.out_dim);
  out.hidden_size = static_cast<int32_t>(gh.in_dim);
  out.total_slab_bytes = 0;
  out.max_gate_bytes = 0;
  out.max_up_bytes = 0;
  out.max_down_bytes = 0;
  out.max_slot_bytes = 0;
  for (int32_t e = 0; e < out.num_experts; ++e) {
    const auto& ge = out.gate_entries[static_cast<size_t>(e)];
    const auto& ue = out.up_entries[static_cast<size_t>(e)];
    const auto& de = out.down_entries[static_cast<size_t>(e)];
    ORT_RETURN_IF_NOT(ge.packed_type == ue.packed_type && ge.bits_code == ue.bits_code,
                      "MoEPacked CPTC_INT8_VAR requires matching gate and up bitrate for expert ", e);
    const size_t gb = ge.byte_length;
    const size_t ub = ue.byte_length;
    const size_t db = de.byte_length;
    out.total_slab_bytes += gb + ub + db;
    out.max_gate_bytes = std::max(out.max_gate_bytes, gb);
    out.max_up_bytes = std::max(out.max_up_bytes, ub);
    out.max_down_bytes = std::max(out.max_down_bytes, db);
    out.max_slot_bytes = std::max(out.max_slot_bytes, gb + ub + db);
  }
  return Status::OK();
}

// True when the CUDA EP may capture CUDA graphs for this session.
bool MoEPackedGraphCaptureMayBeEnabled(const OpKernelInfo& info) {
  const auto& options = info.GetConfigOptions();
  for (const auto* key :
       {"ep.cuda.enable_cuda_graph", "ep.CUDAExecutionProvider.enable_cuda_graph", "enable_cuda_graph"}) {
    const auto graph = options.GetConfigEntry(key);
    if (graph.has_value() && *graph != "0" && *graph != "false") return true;
  }
#ifdef BUILD_CUDA_EP_AS_PLUGIN
  return onnxruntime::cuda::detail::GetCudaKernelAdapterRuntimeConfigForProvider(info.GetExecutionProvider())
      ->enable_cuda_graph;
#else
  return info.GetExecutionProvider()->IsGraphCaptureEnabled();
#endif
}

}  // namespace

template <typename T>
MoEPacked<T>::MoEPacked(const OpKernelInfo& info) : CudaKernel(info) {
  k_ = info.GetAttrOrDefault<int64_t>("k", 1);
  ORT_ENFORCE(k_ > 0 && k_ <= 32,
              "MoEPacked requires k in 1..32; softmax routing requires k <= 16");
  normalize_routing_weights_ = info.GetAttrOrDefault<int64_t>("normalize_routing_weights", 1);
  routed_scaling_factor_ = info.GetAttrOrDefault<float>("routed_scaling_factor", 1.0f);
  routing_epsilon_ = info.GetAttrOrDefault<float>("routing_epsilon", 0.0f);
  ORT_ENFORCE(std::isfinite(routed_scaling_factor_),
              "MoEPacked routed_scaling_factor must be finite");
  ORT_ENFORCE(std::isfinite(routing_epsilon_) && routing_epsilon_ >= 0.0f,
              "MoEPacked routing_epsilon must be finite and >= 0");
  activation_type_ = info.GetAttrOrDefault<std::string>("activation_type", "swiglu");
  if (activation_type_ == "relu_squared") activation_type_ = "relu2";
  ORT_ENFORCE(activation_type_ == "swiglu" || activation_type_ == "relu2" || activation_type_ == "situ",
              "MoEPacked supports activation_type='swiglu', 'relu2' ('relu_squared' alias), or 'situ'");
  routing_type_ = info.GetAttrOrDefault<std::string>("routing_type", "softmax");
  ORT_ENFORCE(routing_type_ == "softmax" || routing_type_ == "sigmoid",
              "MoEPacked supports routing_type='softmax' or 'sigmoid'");
  relu2_softcap_ = info.GetAttrOrDefault<float>("relu2_softcap", 0.0f);
  ORT_ENFORCE(std::isfinite(relu2_softcap_) && relu2_softcap_ >= 0.0f, "MoEPacked relu2_softcap must be finite and >= 0");
  situ_beta_ = info.GetAttrOrDefault<float>("situ_beta", 4.0f);
  situ_linear_beta_ = info.GetAttrOrDefault<float>("situ_linear_beta", 25.0f);
  ORT_ENFORCE(std::isfinite(situ_beta_) && situ_beta_ > 0.0f &&
                  std::isfinite(situ_linear_beta_) && situ_linear_beta_ >= 0.0f,
              "MoEPacked situ_beta must be > 0 and situ_linear_beta must be >= 0");
  ORT_ENFORCE(info.GetAttr<int64_t>("gate_type", &gate_type_).IsOK(), "MoEPacked requires gate_type");
  up_type_ = info.GetAttrOrDefault<int64_t>("up_type", -1);
  has_up_type_ = (up_type_ >= 0);
  if ((activation_type_ == "swiglu" || activation_type_ == "situ") && up_type_ < 0) {
    // Omitted up_type defaults to gate_type for fused [num_experts, 2 * inter_size, row_bytes] gate_up weights.
    up_type_ = gate_type_;
  }
  ORT_ENFORCE(info.GetAttr<int64_t>("down_type", &down_type_).IsOK(), "MoEPacked requires down_type");
  const auto is_type_ok = [](int64_t gt) {
    return (gguf_quant::IsGgmlTypeSupported(gt) && gt != gguf_quant::kGgmlTypePTQ1_0) ||
           gt == gguf_quant::kGgmlTypeNVFP4
#if defined(USE_TRELLIS)
           || gguf_quant::IsTrellisMoEAnyType(gt)
#endif
        ;
  };
  ORT_ENFORCE(is_type_ok(gate_type_), "MoEPacked: unsupported gate_type=", gate_type_);
  ORT_ENFORCE(activation_type_ == "relu2" || is_type_ok(up_type_),
              "MoEPacked: unsupported up_type=", up_type_);
  ORT_ENFORCE(is_type_ok(down_type_), "MoEPacked: unsupported down_type=", down_type_);
  const bool gate_exl3 = gguf_quant::IsExl3Type(gate_type_);
  const bool gate_cptc_var = gguf_quant::IsCptcVarType(gate_type_);
  const bool gate_cptc = gguf_quant::IsCptcMoEAnyType(gate_type_);
  const bool gate_trellis = gate_exl3 || gate_cptc;
  const char* trellis_label = (gate_cptc || gguf_quant::IsCptcMoEAnyType(down_type_) ||
                               (activation_type_ != "relu2" && gguf_quant::IsCptcMoEAnyType(up_type_)))
                                  ? "CPTC"
                                  : "EXL3";
  ORT_ENFORCE(gate_exl3 == gguf_quant::IsExl3Type(down_type_) &&
                  gate_cptc == gguf_quant::IsCptcMoEAnyType(down_type_) &&
                  gate_cptc_var == gguf_quant::IsCptcVarType(down_type_) &&
                  (activation_type_ == "relu2" || !gguf_quant::IsTrellisMoEAnyType(up_type_) || gate_trellis) &&
                  (!gate_trellis || (activation_type_ != "relu2" && up_type_ == gate_type_) ||
                   (activation_type_ == "relu2" && gate_cptc)),
              "MoEPacked ", trellis_label,
              " experts require matching gate, up and down weights, the same gate and up type, and swiglu or situ "
              "(CPTC also supports relu2 with omitted up weights)");
  ORT_ENFORCE(!gate_trellis || GetDeviceProp().major >= 8,
              "MoEPacked EXL3/CPTC experts require compute capability 8.0 or higher");
  if (gate_exl3) {
    bool exl3_kernels_supported = false;
    ORT_THROW_IF_ERROR(GetMoEPackedExl3KernelSupport(GetDeviceId(), exl3_kernels_supported));
    ORT_ENFORCE(exl3_kernels_supported,
                "MoEPacked EXL3 experts require kernels compiled for compute capability 8.0 or higher");
  } else if (gate_cptc) {
    bool cptc_kernels_supported = false;
    ORT_THROW_IF_ERROR(GetMoEPackedCptcKernelSupport(GetDeviceId(), cptc_kernels_supported));
    ORT_ENFORCE(cptc_kernels_supported,
                "MoEPacked CPTC experts require kernels compiled for compute capability 8.0 or higher");
  }
  ORT_ENFORCE(activation_type_ != "relu2" || gate_cptc ||
                  (gate_type_ == gguf_quant::kGgmlTypeIQ2_XXS && down_type_ == gguf_quant::kGgmlTypeIQ2_XXS),
              "MoEPacked relu2 currently requires IQ2_XXS or CPTC gate and down weights");
  if constexpr (std::is_same_v<T, BFloat16>) {
    ORT_ENFORCE(GetDeviceProp().major >= 8, "MoEPacked BF16 requires compute capability 8.0 or higher");
    ORT_THROW_IF_ERROR(GetMoEPackedBf16KernelSupport(GetDeviceId(), bf16_tc_supported_, &sm90_wgmma_supported_));
  }
#ifdef BUILD_CUDA_EP_AS_PLUGIN
  if (info.GetKernelInfo().GetOutputCount() >= 1) {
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
  {
    const auto& out_defs = info.node().OutputDefs();
    if (!out_defs.empty() && out_defs[0] != nullptr && out_defs[0]->Exists()) {
      std::vector<std::string> input_names;
      input_names.reserve(info.node().InputDefs().size());
      for (const NodeArg* inp : info.node().InputDefs()) {
        input_names.push_back((inp != nullptr && inp->Exists()) ? inp->Name() : std::string{});
      }
      output0_name_ = onnxruntime::cuda::MoeSharedExpertBridge::MakeRoutedOutputKey(
          static_cast<const void*>(&info.node()), info.node().OpType(), info.node().Name(), input_names,
          out_defs[0]->Name());
    }
  }
#endif

  // Check if expert inputs 2..4 were placed on CPU by PlaceMoeOffloadInitializersOnCpu for hybrid offload.
  const Tensor* gate_w = nullptr;
  const Tensor* up_w = nullptr;
  const Tensor* down_w = nullptr;
  const bool has_const_up = info.TryGetConstantInput(3, &up_w) && up_w != nullptr;
  const bool has_const_weights =
      info.TryGetConstantInput(2, &gate_w) && gate_w && info.TryGetConstantInput(4, &down_w) && down_w;
  // relu2 experts have no up projection; the gate container stands in for it so the tables stay complete.
  const bool var_relu2 = gate_cptc_var && activation_type_ == "relu2" && !has_const_up;
  if (var_relu2 && has_const_weights) up_w = gate_w;
  const bool var_shape_ok = has_const_weights && gate_cptc_var && (has_const_up || var_relu2) &&
                            gate_w->Shape().NumDimensions() == 1 &&
                            up_w->Shape().NumDimensions() == 1 && down_w->Shape().NumDimensions() == 1;
  const bool fixed_shape_ok = has_const_weights && !gate_cptc_var && gate_w->Shape().NumDimensions() == 3 &&
                              (!has_const_up || up_w->Shape().NumDimensions() == 3) &&
                              down_w->Shape().NumDimensions() == 3 &&
                              (has_const_up || (gate_w->Shape()[1] % 2 == 0));

  // For non-offload full-GPU CPTC_INT8_VAR constant weights, parse the headers once and upload tiny device tables.
  if (gate_cptc_var && has_const_weights && var_shape_ok &&
      gate_w->Location().device.Type() == OrtDevice::GPU &&
      up_w->Location().device.Type() == OrtDevice::GPU &&
      down_w->Location().device.Type() == OrtDevice::GPU) {
    ParsedVarCptcMeta meta{};
    ORT_THROW_IF_ERROR(ParseVarCptcTriple(*gate_w, *up_w, *down_w, meta));
    AllocatorPtr alloc = info.GetAllocator(OrtMemTypeDefault);
    ORT_ENFORCE(alloc != nullptr, "MoEPacked CPTC_INT8_VAR requires a valid CUDA device allocator");
    const size_t n_e = static_cast<size_t>(meta.num_experts);
    std::vector<const uint8_t*> h_g(n_e), h_u(n_e), h_d(n_e);
    std::vector<uint8_t> h_gb(n_e), h_db(n_e);
    const uint8_t* g_base = static_cast<const uint8_t*>(gate_w->DataRaw());
    const uint8_t* u_base = static_cast<const uint8_t*>(up_w->DataRaw());
    const uint8_t* d_base = static_cast<const uint8_t*>(down_w->DataRaw());
    for (size_t e = 0; e < n_e; ++e) {
      h_g[e] = g_base + meta.gate_entries[e].byte_offset;
      h_u[e] = u_base + meta.up_entries[e].byte_offset;
      h_d[e] = d_base + meta.down_entries[e].byte_offset;
      h_gb[e] = meta.gate_entries[e].bits_code;
      h_db[e] = meta.down_entries[e].bits_code;
    }
    d_var_gate_ptrs_ = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, n_e, false, nullptr);
    d_var_up_ptrs_ = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, n_e, false, nullptr);
    d_var_down_ptrs_ = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, n_e, false, nullptr);
    d_var_gate_bits_ = IAllocator::MakeUniquePtr<uint8_t>(alloc, n_e, false, nullptr);
    d_var_down_bits_ = IAllocator::MakeUniquePtr<uint8_t>(alloc, n_e, false, nullptr);
    ORT_THROW_IF_ERROR(CUDA_CALL(cudaMemcpy(d_var_gate_ptrs_.get(), h_g.data(), n_e * sizeof(const uint8_t*), cudaMemcpyHostToDevice)));
    ORT_THROW_IF_ERROR(CUDA_CALL(cudaMemcpy(d_var_up_ptrs_.get(), h_u.data(), n_e * sizeof(const uint8_t*), cudaMemcpyHostToDevice)));
    ORT_THROW_IF_ERROR(CUDA_CALL(cudaMemcpy(d_var_down_ptrs_.get(), h_d.data(), n_e * sizeof(const uint8_t*), cudaMemcpyHostToDevice)));
    ORT_THROW_IF_ERROR(CUDA_CALL(cudaMemcpy(d_var_gate_bits_.get(), h_gb.data(), n_e, cudaMemcpyHostToDevice)));
    ORT_THROW_IF_ERROR(CUDA_CALL(cudaMemcpy(d_var_down_bits_.get(), h_db.data(), n_e, cudaMemcpyHostToDevice)));
    var_num_experts_ = meta.num_experts;
    var_inter_size_ = meta.inter_size;
    var_hidden_size_ = meta.hidden_size;
    var_cached_gate_base_ = g_base;
    var_cached_up_base_ = u_base;
    var_cached_down_base_ = d_base;
  }

  if ((activation_type_ == "swiglu" || activation_type_ == "situ" || var_relu2) &&
      has_const_weights &&
      gate_w->Location().device.Type() == OrtDevice::CPU &&
      (!has_const_up || up_w->Location().device.Type() == OrtDevice::CPU) &&
      down_w->Location().device.Type() == OrtDevice::CPU &&
      (var_shape_ok || fixed_shape_ok)) {
    using onnxruntime::moe_offload::MoeOffloadSessionPolicy;
    auto controller = GetQMoESessionController();
    std::filesystem::path model_path = controller ? controller->GetModelPath() : std::filesystem::path{};
    ORT_THROW_IF_ERROR(MoeOffloadSessionPolicy::ParseFromConfigOptions(
        info.GetConfigOptions(), model_path, offload_policy_));
    if (controller != nullptr && offload_policy_.mode != onnxruntime::moe_offload::OffloadMode::kDisabled) {
      auto get_input_name = [&](size_t slot) -> std::string {
#ifdef BUILD_CUDA_EP_AS_PLUGIN
        if (slot < info.GetKernelInfo().GetInputCount()) {
          return info.GetKernelInfo().GetInputName(slot);
        }
#else
        const auto& in_defs = info.node().InputDefs();
        if (slot < in_defs.size() && in_defs[slot] != nullptr && in_defs[slot]->Exists()) {
          return in_defs[slot]->Name();
        }
#endif
        return {};
      };
      int32_t parsed_layer = -1;
      if (MoeOffloadSessionPolicy::TryExtractLayerIndexFromName(info.node().Name(), parsed_layer)) {
        offload_layer_index_ = parsed_layer;
      } else {
        const std::string in2_name = get_input_name(2);
        if (!in2_name.empty() && MoeOffloadSessionPolicy::TryExtractLayerIndexFromName(in2_name, parsed_layer)) {
          offload_layer_index_ = parsed_layer;
        }
      }

      int32_t num_e = 0;
      int32_t inter = 0;
      int32_t hid = 0;
      ParsedVarCptcMeta var_meta{};
      if (gate_cptc_var) {
        ORT_THROW_IF_ERROR(ParseVarCptcTriple(*gate_w, *up_w, *down_w, var_meta, nullptr, var_relu2));
        num_e = var_meta.num_experts;
        inter = var_meta.inter_size;
        hid = var_meta.hidden_size;
      } else {
        num_e = static_cast<int32_t>(gate_w->Shape()[0]);
        inter = static_cast<int32_t>(has_const_up ? gate_w->Shape()[1] : (gate_w->Shape()[1] / 2));
        hid = static_cast<int32_t>(down_w->Shape()[1]);
      }
      // Pre-populate the OpKernelInfo adapter's allocator cache while OrtKernelInfo is still live during CreateKernel.
      static_cast<void>(info.GetAllocator(OrtMemTypeDefault));
      const std::string q8_cfg = info.GetConfigOptions().GetConfigOrDefault("ep.cuda.moe_packed_cpu_q8_dot", "");
      const int parsed_q8_mode = ParseOptionalQ8Mode(q8_cfg);
      if (parsed_q8_mode >= 0) {
        SetNodeCpuQ8Mode(this, parsed_q8_mode);
      }
      settings_ = ResolveMoEPackedSessionSettings(info);
#if defined(_WIN32)
      if (settings_.raise_cpu_thread_priority) qmoe::RaiseWindowsCpuExpertThreads();
#endif
      offload_source_desc_.op_type = "MoEPacked";
      offload_source_desc_.quant_type = "gguf";
      offload_source_desc_.stable_node_id = info.node().Name();
      offload_source_desc_.layer_index = offload_layer_index_;
      offload_source_desc_.num_experts = num_e;
      offload_source_desc_.top_k = static_cast<int32_t>(k_);
      offload_source_desc_.hidden_size = hid;
      offload_source_desc_.inter_size = inter;
      offload_source_desc_.block_size = 32;
      offload_source_desc_.weight_bits = 2;
      offload_source_desc_.weights_prepacked = true;
      offload_source_desc_.placement.device_id = controller->DeviceId();
      offload_source_desc_.shard_spec.global_num_experts = num_e;
      offload_source_desc_.shard_spec.local_num_experts = num_e;
      offload_source_desc_.shard_spec.global_hidden_size = hid;
      offload_source_desc_.shard_spec.global_inter_size = inter;
      offload_source_desc_.shard_spec.local_hidden_size = hid;
      offload_source_desc_.shard_spec.local_inter_size = inter;
      offload_source_desc_.shard_spec.quant_block_size = 32;

      static_cast<void>(
          onnxruntime::moe_offload::PromoteFileMappingToSharedReadOnly(gate_w->DataRaw(), gate_w->SizeInBytes()));
      if (has_const_up) {
        static_cast<void>(
            onnxruntime::moe_offload::PromoteFileMappingToSharedReadOnly(up_w->DataRaw(), up_w->SizeInBytes()));
      }
      static_cast<void>(
          onnxruntime::moe_offload::PromoteFileMappingToSharedReadOnly(down_w->DataRaw(), down_w->SizeInBytes()));

      auto record_slice = [&](onnxruntime::moe_offload::ExpertBankKind kind, int slot_idx, const Tensor* t) {
        onnxruntime::moe_offload::MoeExpertBankSlice slice;
        slice.kind = kind;
        slice.input_index = slot_idx;
        slice.initializer_name = get_input_name(static_cast<size_t>(slot_idx));
        slice.elem_type = static_cast<ONNXTensorElementDataType>(t->GetElementType());
        slice.full_shape = t->Shape();
        slice.total_bytes = t->SizeInBytes();
        slice.bytes_per_expert = t->SizeInBytes() / static_cast<size_t>(num_e);
        slice.host_data = t->DataRaw();
        slice.is_file_mapped = onnxruntime::moe_offload::IsReloadableFileMapping(slice.host_data, slice.total_bytes);
        offload_source_desc_.banks[static_cast<size_t>(kind)] = std::move(slice);
      };
      record_slice(onnxruntime::moe_offload::ExpertBankKind::kFc1Weights, 2, gate_w);
      if (has_const_up) {
        record_slice(onnxruntime::moe_offload::ExpertBankKind::kFc1Scales, 3, up_w);
      }
      record_slice(onnxruntime::moe_offload::ExpertBankKind::kFc2Weights, 4, down_w);
      const Tensor* gu_scale_t = nullptr;
      const Tensor* dn_scale_t = nullptr;
      if (info.TryGetConstantInput(6, &gu_scale_t) && gu_scale_t) {
        record_slice(onnxruntime::moe_offload::ExpertBankKind::kFc1GlobalScale, 6, gu_scale_t);
      }
      if (info.TryGetConstantInput(7, &dn_scale_t) && dn_scale_t) {
        record_slice(onnxruntime::moe_offload::ExpertBankKind::kFc2GlobalScale, 7, dn_scale_t);
      }

      const size_t host_page_size = onnxruntime::cuda::QMoESessionController::GetHostPageSize();
      const auto& gate_bank =
          *offload_source_desc_.banks[static_cast<size_t>(onnxruntime::moe_offload::ExpertBankKind::kFc1Weights)];
      const auto& down_bank =
          *offload_source_desc_.banks[static_cast<size_t>(onnxruntime::moe_offload::ExpertBankKind::kFc2Weights)];
      bool all_file_mapped =
          gate_bank.is_file_mapped && gate_bank.bytes_per_expert >= host_page_size &&
          down_bank.is_file_mapped && down_bank.bytes_per_expert >= host_page_size;
      if (has_const_up) {
        const auto& up_bank =
            *offload_source_desc_.banks[static_cast<size_t>(onnxruntime::moe_offload::ExpertBankKind::kFc1Scales)];
        all_file_mapped = all_file_mapped && up_bank.is_file_mapped && up_bank.bytes_per_expert >= host_page_size;
      }
      const size_t slot_bytes =
          gate_cptc_var
              ? ((var_meta.total_slab_bytes + static_cast<size_t>(num_e) - 1u) / static_cast<size_t>(num_e))
              : ((gate_w->SizeInBytes() + (has_const_up ? up_w->SizeInBytes() : 0) + down_w->SizeInBytes()) /
                 static_cast<size_t>(num_e));
      offload_capabilities_.supports_full_gpu_resident = true;
      offload_capabilities_.supports_hybrid_doorbell_decode = true;
      offload_capabilities_.supports_gpu_streaming_prefill = true;
      // When all expert banks are reloadable file mappings (e.g., GGUF), bounded host_expert_bytes caps are honored
      // via madvise(MADV_DONTNEED) on tail cold experts; in-memory initializers still reject caps below the cold complement.
      offload_capabilities_.supports_file_backed_bounded_host_cache = !gate_cptc_var && all_file_mapped;
      offload_capabilities_.supports_cuda_graph_capture = true;
      offload_capabilities_.supports_peer_residency = !gate_cptc_var;
      offload_capabilities_.decode_kernel_skips_negative_slots = true;
      offload_capabilities_.source_bytes_per_expert = slot_bytes;
      offload_capabilities_.gpu_slot_bytes = slot_bytes;
      offload_capabilities_.gpu_fixed_table_bytes = static_cast<size_t>(2) * num_e * sizeof(int32_t);
      offload_capabilities_.cpu_slot_bytes = slot_bytes;
      offload_capabilities_.min_host_cache_slots = 1;

      auto fmt_prio = [](int64_t gt) -> int32_t {
        if (gt == gguf_quant::kGgmlTypeQ3_K || gt == gguf_quant::kGgmlTypeQ4_K ||
            gt == gguf_quant::kGgmlTypeQ5_K || gt == gguf_quant::kGgmlTypeQ6_K ||
            gt == gguf_quant::kGgmlTypeIQ4_XS || gt == gguf_quant::kGgmlTypeIQ3_S ||
            gt == gguf_quant::kGgmlTypeIQ1_S) {
          return 2;
        }
        return 0;
      };
      controller->RegisterMoeOffloadNode(this, offload_policy_, offload_layer_index_);
      controller->SetNodeFormatPriority(this, std::max(fmt_prio(gate_type_), fmt_prio(down_type_)));
      offload_source_desc_.layer_index = offload_layer_index_;
      offload_node_registered_ = true;
    }
  }
}

template <typename T>
MoEPacked<T>::~MoEPacked() {
  EraseNodeCpuQ8Mode(this);
  decode_l2_prefetch::Registry::Instance().ForgetMoeLayer(GetSessionKey(), this);
  if (offload_node_registered_) {
    if (auto controller = GetQMoESessionController()) {
      if (offload_state_ != nullptr) {
        controller->UnregisterOffloadNode(this);
      }
      controller->UnregisterMoeOffloadNode(this);
    }
  }
}

template <typename T>
Status MoEPacked<T>::InitializeAdmittedPlan(const onnxruntime::moe_offload::MoeOffloadSessionPolicy& policy,
                                            const onnxruntime::moe_offload::MoeNodeExecutionPlan& plan) {
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(GetDeviceId())));
  offload_policy_ = policy;
  offload_plan_ = plan;
  offload_layer_index_ = plan.layer_index;

  const Tensor* gate_w = nullptr;
  const Tensor* up_w = nullptr;
  const Tensor* down_w = nullptr;
  const bool has_const_up = Info().TryGetConstantInput(3, &up_w) && up_w != nullptr;
  const bool is_var_cptc = gguf_quant::IsCptcVarType(gate_type_);
  const bool var_relu2 = is_var_cptc && activation_type_ == "relu2" && !has_const_up;
  ORT_RETURN_IF_NOT(Info().TryGetConstantInput(2, &gate_w) && gate_w &&
                        Info().TryGetConstantInput(4, &down_w) && down_w &&
                        (is_var_cptc ? (has_const_up || var_relu2) : (has_const_up || gate_w->Shape()[1] % 2 == 0)),
                    "MoEPacked InitializeAdmittedPlan requires constant expert weight inputs.");
  if (var_relu2) up_w = gate_w;

  auto st = std::make_shared<MoEPackedOffloadState>();
  st->device_id = GetDeviceId();
  st->layer_index = plan.layer_index;
  st->is_var_cptc = is_var_cptc;
  if (is_var_cptc) {
    ParsedVarCptcMeta meta{};
    ORT_RETURN_IF_ERROR(ParseVarCptcTriple(*gate_w, *up_w, *down_w, meta, nullptr, var_relu2));
    st->num_experts = meta.num_experts;
    st->inter_size = meta.inter_size;
    st->hidden_size = meta.hidden_size;
    const size_t n_e = static_cast<size_t>(meta.num_experts);
    st->var_host_gate_off.resize(n_e);
    st->var_host_up_off.resize(n_e);
    st->var_host_down_off.resize(n_e);
    st->var_expert_gate_bytes.resize(n_e);
    st->var_expert_up_bytes.resize(n_e);
    st->var_expert_down_bytes.resize(n_e);
    st->var_expert_gate_type.resize(n_e);
    st->var_expert_down_type.resize(n_e);
    st->var_expert_gate_bits.resize(n_e);
    st->var_expert_down_bits.resize(n_e);
    for (size_t e = 0; e < n_e; ++e) {
      st->var_host_gate_off[e] = meta.gate_entries[e].byte_offset;
      st->var_host_up_off[e] = meta.up_entries[e].byte_offset;
      st->var_host_down_off[e] = meta.down_entries[e].byte_offset;
      st->var_expert_gate_bytes[e] = meta.gate_entries[e].byte_length;
      st->var_expert_up_bytes[e] = meta.up_entries[e].byte_length;
      st->var_expert_down_bytes[e] = meta.down_entries[e].byte_length;
      st->var_expert_gate_type[e] = meta.gate_entries[e].packed_type;
      st->var_expert_down_type[e] = meta.down_entries[e].packed_type;
      st->var_expert_gate_bits[e] = meta.gate_entries[e].bits_code;
      st->var_expert_down_bits[e] = meta.down_entries[e].bits_code;
    }
    st->var_max_slot_bytes = meta.max_slot_bytes;
    st->gate_row_bytes = 0;
    st->up_row_bytes = 0;
    st->down_row_bytes = 0;
    st->gate_exp_bytes = meta.max_gate_bytes;
    st->up_exp_bytes = meta.max_up_bytes;
    st->down_exp_bytes = meta.max_down_bytes;
    st->host_gate_exp_stride = 0;
    st->host_up_exp_stride = 0;
    st->slot_bytes = (meta.total_slab_bytes + n_e - 1u) / n_e;
  } else {
    st->num_experts = static_cast<int32_t>(gate_w->Shape()[0]);
    st->inter_size = static_cast<int32_t>(has_const_up ? gate_w->Shape()[1] : (gate_w->Shape()[1] / 2));
    st->hidden_size = static_cast<int32_t>(down_w->Shape()[1]);
    st->gate_row_bytes = static_cast<size_t>(gate_w->Shape()[2]);
    st->up_row_bytes = static_cast<size_t>(has_const_up ? up_w->Shape()[2] : gate_w->Shape()[2]);
    st->down_row_bytes = static_cast<size_t>(down_w->Shape()[2]);
    st->gate_exp_bytes = static_cast<size_t>(st->inter_size) * st->gate_row_bytes;
    st->up_exp_bytes = static_cast<size_t>(st->inter_size) * st->up_row_bytes;
    st->down_exp_bytes = static_cast<size_t>(st->hidden_size) * st->down_row_bytes;
    st->host_gate_exp_stride = has_const_up ? st->gate_exp_bytes : (2 * st->gate_exp_bytes);
    st->host_up_exp_stride = has_const_up ? st->up_exp_bytes : (2 * st->gate_exp_bytes);
    st->slot_bytes = st->gate_exp_bytes + st->up_exp_bytes + st->down_exp_bytes;
  }
  st->k = static_cast<int32_t>(k_);
  st->is_bf16 = std::is_same_v<T, BFloat16>;
  st->normalize_routing_weights = (normalize_routing_weights_ != 0);
  st->situ_activation = (activation_type_ == "situ");
  st->situ_beta = situ_beta_;
  st->situ_linear_beta = situ_linear_beta_;
  st->relu_squared = var_relu2;
  st->relu2_softcap = relu2_softcap_;
  st->sigmoid_routing = (routing_type_ == "sigmoid");
  st->routed_scaling_factor = routed_scaling_factor_;
  st->routing_epsilon = routing_epsilon_;
  st->gate_type = static_cast<int>(gate_type_);
  st->up_type = static_cast<int>(var_relu2 ? gate_type_ : up_type_);
  st->down_type = static_cast<int>(down_type_);

  st->host_gate_w = static_cast<const uint8_t*>(gate_w->DataRaw());
  st->host_up_w = (is_var_cptc || has_const_up) ? static_cast<const uint8_t*>(up_w->DataRaw())
                                                : (st->host_gate_w + st->gate_exp_bytes);
  st->host_down_w = static_cast<const uint8_t*>(down_w->DataRaw());

  auto copy_scale_to_host = [&](int slot_idx, std::vector<float>& dst) -> Status {
    const Tensor* sc_t = nullptr;
    if (!Info().TryGetConstantInput(slot_idx, &sc_t) || !sc_t) return Status::OK();
    ORT_RETURN_IF_NOT(sc_t->Shape() == TensorShape({st->num_experts}),
                      "MoEPacked scale input ", slot_idx, " must have shape [num_experts].");
    dst.resize(static_cast<size_t>(st->num_experts));
    const size_t nbytes = static_cast<size_t>(st->num_experts) * sizeof(float);
    if (sc_t->Location().device.Type() == OrtDevice::CPU) {
      std::memcpy(dst.data(), sc_t->Data<float>(), nbytes);
    } else {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(dst.data(), sc_t->Data<float>(), nbytes, cudaMemcpyDeviceToHost)));
    }
    return Status::OK();
  };
  ORT_RETURN_IF_ERROR(copy_scale_to_host(6, st->host_gate_up_scales));
  ORT_RETURN_IF_ERROR(copy_scale_to_host(7, st->host_down_scales));

  st->tail_sub_threshold = policy.tail_substitution_threshold;
  st->tail_sub_min_rank = policy.tail_substitution_min_rank;
  st->min_expert_weight = policy.min_expert_weight;
  st->skip_tail_cold_only = policy.skip_tail_cold_only;
  const std::string det_env = GetEnvironmentVar("ORT_QMOE_DETERMINISTIC_REPLAY");
  const bool det_replay = !det_env.empty() && det_env != "0";
  st->is_adaptive = !det_replay && (policy.placement == onnxruntime::moe_offload::PlacementPolicy::kAdaptive);
  st->cpu_execution_enabled = (policy.cpu_execution != onnxruntime::moe_offload::CpuExecutionMode::kDisabled);
  st->cpu_q8_dot_mode = GetNodeCpuQ8Mode(this);
  st->cpu_threads = MoEPackedParallelPool::ResolveThreads(policy.cpu_threads);
  st->cpu_wide_rows = settings_.cpu_wide_rows;
  st->host_vmm_prefault = settings_.host_vmm_prefault;
  st->exl3_cpu_int8 = settings_.exl3_cpu_int8;
  st->promos_per_step = settings_.promos_per_step;
  st->promos_per_layer = settings_.promos_per_layer;
  st->promo_pace_gbps = settings_.promo_pace_gbps;
  st->session_controller = GetQMoESessionController();
  st->x_f32_buf.resize(static_cast<size_t>(kMoEPackedMaxDecodeRows) * kMoEPackedMaxHiddenSize, 0.0f);
  st->inter_buf.resize(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * st->inter_size, 0.0f);
  st->ranked_experts = plan.ranked_experts;
  st->source_desc = offload_source_desc_;
  st->host_cache_slots = plan.host_cache_slots;
  st->has_initial_profile = !plan.initial_resident_experts.empty();
  st->profile_rank.assign(static_cast<size_t>(st->num_experts), st->num_experts);
  for (size_t r = 0; r < plan.ranked_experts.size(); ++r) {
    const int32_t exp = plan.ranked_experts[r];
    if (exp >= 0 && exp < st->num_experts) {
      st->profile_rank[static_cast<size_t>(exp)] =
          std::min(st->profile_rank[static_cast<size_t>(exp)], static_cast<int32_t>(r));
    }
  }

  AllocatorPtr alloc = Info().GetAllocator(OrtMemTypeDefault);
  ORT_RETURN_IF_NOT(alloc != nullptr, "MoEPacked InitializeAdmittedPlan requires a valid CUDA device allocator.");

  if (plan.shared_weight_primary_layer >= 0 && st->session_controller) {
    st->shared_primary = SharedMoEPackedPrimaryRegistry::Find(
        st->session_controller.get(), plan.shared_weight_primary_layer);
    ORT_RETURN_IF_NOT(st->shared_primary != nullptr,
                      "MoEPacked follower layer ", plan.layer_index,
                      " could not find shared primary layer ", plan.shared_weight_primary_layer, ".");
    st->resident_slots = st->shared_primary->resident_slots;
    st->live_resident_slots = st->shared_primary->live_resident_slots;
    st->core_slots = st->shared_primary->core_slots;
    st->max_physical_slots = st->shared_primary->max_physical_slots;
    st->active_physical_slots = st->shared_primary->active_physical_slots;
  } else {
    st->resident_slots = std::clamp<int32_t>(plan.resident_slots, 0, st->num_experts);
    st->core_slots = std::clamp<int32_t>(plan.core_resident_slots, 0, st->resident_slots);
    st->host_expert_to_slot.assign(static_cast<size_t>(st->num_experts), -1);
    st->expert_ema.assign(static_cast<size_t>(st->num_experts), 0.0f);

    st->slot_to_expert.reserve(static_cast<size_t>(st->resident_slots));
    const bool use_ranked_order = !plan.initial_resident_experts.empty() &&
                                  (st->resident_slots < st->num_experts || st->core_slots < st->resident_slots);
    if (!use_ranked_order && st->resident_slots == st->num_experts) {
      for (int32_t exp = 0; exp < st->num_experts; ++exp) {
        st->host_expert_to_slot[static_cast<size_t>(exp)] = exp;
        st->slot_to_expert.push_back(exp);
        st->expert_ema[static_cast<size_t>(exp)] = 4.0f;
      }
    } else {
      for (int32_t exp : plan.initial_resident_experts) {
        if (static_cast<int32_t>(st->slot_to_expert.size()) >= st->resident_slots) break;
        if (exp >= 0 && exp < st->num_experts && st->host_expert_to_slot[static_cast<size_t>(exp)] < 0) {
          const int32_t slot = static_cast<int32_t>(st->slot_to_expert.size());
          st->host_expert_to_slot[static_cast<size_t>(exp)] = slot;
          st->slot_to_expert.push_back(exp);
          st->expert_ema[static_cast<size_t>(exp)] =
              10.0f - 6.0f * (static_cast<float>(slot) / static_cast<float>(std::max(1, st->resident_slots)));
        }
      }
      for (int32_t exp = 0; exp < st->num_experts && static_cast<int32_t>(st->slot_to_expert.size()) < st->resident_slots; ++exp) {
        if (st->host_expert_to_slot[static_cast<size_t>(exp)] < 0) {
          const int32_t slot = static_cast<int32_t>(st->slot_to_expert.size());
          st->host_expert_to_slot[static_cast<size_t>(exp)] = slot;
          st->slot_to_expert.push_back(exp);
          st->expert_ema[static_cast<size_t>(exp)] = 2.0f;
        }
      }
    }
    // For variable-rate CPTC, hot experts can be wider than the layer-average slot_bytes reported to admission.
    // Trim trailing resident slots when partial-resident so the exact compact GPU allocation never exceeds the
    // admitted per-layer VRAM budget (when resident_slots == num_experts, all experts fit in the exact sum).
    if (st->is_var_cptc && !st->slot_to_expert.empty() &&
        static_cast<int32_t>(st->slot_to_expert.size()) < st->num_experts) {
      const size_t budget_bytes = static_cast<size_t>(plan.resident_slots) * offload_capabilities_.gpu_slot_bytes;
      size_t used_bytes = 0;
      size_t keep = 0;
      for (size_t s = 0; s < st->slot_to_expert.size(); ++s) {
        const size_t eb = st->ExpertTotalBytes(st->slot_to_expert[s]);
        if (used_bytes + eb > budget_bytes) break;
        used_bytes += eb;
        ++keep;
      }
      for (size_t s = keep; s < st->slot_to_expert.size(); ++s) {
        st->host_expert_to_slot[static_cast<size_t>(st->slot_to_expert[s])] = -1;
      }
      st->slot_to_expert.resize(keep);
    }
    st->resident_slots = static_cast<int32_t>(st->slot_to_expert.size());
    st->live_resident_slots = st->resident_slots;
    st->core_slots = st->is_var_cptc ? st->resident_slots : std::min(st->core_slots, st->resident_slots);
    st->max_physical_slots = st->resident_slots;
    st->active_physical_slots = st->resident_slots;

    if (st->resident_slots > 0) {
      if (st->is_var_cptc) {
        // Compact variable-size GPU slot bank: zero padding waste; each slot holds its initial hot expert's capacity.
        const size_t rs = static_cast<size_t>(st->resident_slots);
        st->var_slot_gate_off.resize(rs);
        st->var_slot_up_off.resize(rs);
        st->var_slot_down_off.resize(rs);
        st->var_slot_gate_cap.resize(rs);
        st->var_slot_up_cap.resize(rs);
        st->var_slot_down_cap.resize(rs);
        st->var_slot_gate_bits.resize(rs);
        st->var_slot_down_bits.resize(rs);
        size_t total_gate = 0, total_up = 0, total_down = 0;
        for (size_t s = 0; s < rs; ++s) {
          const int32_t exp = st->slot_to_expert[s];
          const size_t gb = st->ExpertGateBytes(exp);
          const size_t ub = st->ExpertUpBytes(exp);
          const size_t db = st->ExpertDownBytes(exp);
          st->var_slot_gate_off[s] = total_gate;
          st->var_slot_up_off[s] = total_up;
          st->var_slot_down_off[s] = total_down;
          st->var_slot_gate_cap[s] = static_cast<uint32_t>(gb);
          st->var_slot_up_cap[s] = static_cast<uint32_t>(ub);
          st->var_slot_down_cap[s] = static_cast<uint32_t>(db);
          st->var_slot_gate_bits[s] = st->var_expert_gate_bits[static_cast<size_t>(exp)];
          st->var_slot_down_bits[s] = st->var_expert_down_bits[static_cast<size_t>(exp)];
          total_gate += gb;
          total_up += ub;
          total_down += db;
        }
        st->gpu_resident_buf =
            IAllocator::MakeUniquePtr<uint8_t>(alloc, total_gate + total_up + total_down, false, nullptr);
        st->gpu_gate_bank = st->gpu_resident_buf.get();
        st->gpu_up_bank = st->gpu_gate_bank + total_gate;
        st->gpu_down_bank = st->gpu_up_bank + total_up;

        std::vector<const uint8_t*> h_g_ptrs(rs), h_u_ptrs(rs), h_d_ptrs(rs);
        std::vector<float> slot_gu_sc, slot_dn_sc;
        if (!st->host_gate_up_scales.empty()) slot_gu_sc.assign(rs, 1.0f);
        if (!st->host_down_scales.empty()) slot_dn_sc.assign(rs, 1.0f);
        for (size_t s = 0; s < rs; ++s) {
          const int32_t exp = st->slot_to_expert[s];
          uint8_t* dg = st->gpu_gate_bank + st->var_slot_gate_off[s];
          uint8_t* du = st->gpu_up_bank + st->var_slot_up_off[s];
          uint8_t* dd = st->gpu_down_bank + st->var_slot_down_off[s];
          h_g_ptrs[s] = dg;
          h_u_ptrs[s] = st->relu_squared ? dg : du;
          h_d_ptrs[s] = dd;
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              dg, st->host_gate_w + st->var_host_gate_off[static_cast<size_t>(exp)],
              st->var_slot_gate_cap[s], cudaMemcpyHostToDevice)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              du, st->host_up_w + st->var_host_up_off[static_cast<size_t>(exp)],
              st->var_slot_up_cap[s], cudaMemcpyHostToDevice)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              dd, st->host_down_w + st->var_host_down_off[static_cast<size_t>(exp)],
              st->var_slot_down_cap[s], cudaMemcpyHostToDevice)));
          if (!slot_gu_sc.empty()) slot_gu_sc[s] = st->host_gate_up_scales[static_cast<size_t>(exp)];
          if (!slot_dn_sc.empty()) slot_dn_sc[s] = st->host_down_scales[static_cast<size_t>(exp)];
        }
        st->d_slot_gate_ptrs = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, rs, false, nullptr);
        st->d_slot_up_ptrs = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, rs, false, nullptr);
        st->d_slot_down_ptrs = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, rs, false, nullptr);
        st->d_slot_gate_bits = IAllocator::MakeUniquePtr<uint8_t>(alloc, rs, false, nullptr);
        st->d_slot_down_bits = IAllocator::MakeUniquePtr<uint8_t>(alloc, rs, false, nullptr);
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(st->d_slot_gate_ptrs.get(), h_g_ptrs.data(), rs * sizeof(const uint8_t*), cudaMemcpyHostToDevice)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(st->d_slot_up_ptrs.get(), h_u_ptrs.data(), rs * sizeof(const uint8_t*), cudaMemcpyHostToDevice)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(st->d_slot_down_ptrs.get(), h_d_ptrs.data(), rs * sizeof(const uint8_t*), cudaMemcpyHostToDevice)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(st->d_slot_gate_bits.get(), st->var_slot_gate_bits.data(), rs, cudaMemcpyHostToDevice)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(st->d_slot_down_bits.get(), st->var_slot_down_bits.data(), rs, cudaMemcpyHostToDevice)));
        if (!slot_gu_sc.empty()) {
          st->d_res_gate_up_scales = IAllocator::MakeUniquePtr<float>(alloc, slot_gu_sc.size(), false, nullptr);
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              st->d_res_gate_up_scales.get(), slot_gu_sc.data(), slot_gu_sc.size() * sizeof(float), cudaMemcpyHostToDevice)));
        }
        if (!slot_dn_sc.empty()) {
          st->d_res_down_scales = IAllocator::MakeUniquePtr<float>(alloc, slot_dn_sc.size(), false, nullptr);
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              st->d_res_down_scales.get(), slot_dn_sc.data(), slot_dn_sc.size() * sizeof(float), cudaMemcpyHostToDevice)));
        }
      } else {
        const bool want_elastic_vmm =
            (st->core_slots < st->resident_slots) &&
            onnxruntime::cuda::CudaDriverVmmApi::Instance().available;
        if (want_elastic_vmm) {
          const size_t bank_slot_bytes[3] = {st->gate_exp_bytes, st->up_exp_bytes, st->down_exp_bytes};
          auto vmm = onnxruntime::cuda::CudaVmmMultiBankBuffer::TryCreate(
              st->device_id, bank_slot_bytes, 3, st->max_physical_slots, st->core_slots,
              st->session_controller ? st->session_controller->BudgetAccount() : nullptr);
          if (vmm) {
            st->gpu_gate_bank = vmm->BankPtr(0);
            st->gpu_up_bank = vmm->BankPtr(1);
            st->gpu_down_bank = vmm->BankPtr(2);
            st->vmm_resident_buf = std::move(vmm);
          }
        }
        if (!st->vmm_resident_buf) {
          st->core_slots = st->resident_slots;
          const size_t total_gate = static_cast<size_t>(st->resident_slots) * st->gate_exp_bytes;
          const size_t total_up = static_cast<size_t>(st->resident_slots) * st->up_exp_bytes;
          const size_t total_down = static_cast<size_t>(st->resident_slots) * st->down_exp_bytes;
          const std::string vmm_env = GetEnvironmentVar("ORT_MOE_PACKED_ENABLE_VMM");
          const bool allow_vmm =
              !plan.part_of_shared_weight_group && (vmm_env != "0") && (st->resident_slots < st->num_experts);
          auto banks = allow_vmm ? std::make_shared<MoEPackedVmmWeights>() : nullptr;
          if (banks &&
              banks->gate.Allocate(GetDeviceId(), total_gate) &&
              banks->up.Allocate(GetDeviceId(), total_up) &&
              banks->down.Allocate(GetDeviceId(), total_down)) {
            st->gpu_gate_bank = banks->gate.Data();
            st->gpu_up_bank = banks->up.Data();
            st->gpu_down_bank = banks->down.Data();
            st->vmm_weights = std::move(banks);
          } else {
            banks.reset();
            st->gpu_resident_buf = IAllocator::MakeUniquePtr<uint8_t>(alloc, total_gate + total_up + total_down, false, nullptr);
            st->gpu_gate_bank = st->gpu_resident_buf.get();
            st->gpu_up_bank = st->gpu_gate_bank + total_gate;
            st->gpu_down_bank = st->gpu_up_bank + total_up;
          }
        }

        std::vector<int32_t> permanent_uploaded;
        permanent_uploaded.reserve(static_cast<size_t>(st->core_slots));
        std::vector<float> slot_gu_sc;
        std::vector<float> slot_dn_sc;
        if (!st->host_gate_up_scales.empty()) slot_gu_sc.assign(static_cast<size_t>(st->resident_slots), 1.0f);
        if (!st->host_down_scales.empty()) slot_dn_sc.assign(static_cast<size_t>(st->resident_slots), 1.0f);

        for (int32_t s = 0; s < st->resident_slots; ++s) {
          const int32_t exp = st->slot_to_expert[static_cast<size_t>(s)];
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              st->gpu_gate_bank + static_cast<size_t>(s) * st->gate_exp_bytes,
              st->host_gate_w + static_cast<size_t>(exp) * st->host_gate_exp_stride,
              st->gate_exp_bytes, cudaMemcpyHostToDevice)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              st->gpu_up_bank + static_cast<size_t>(s) * st->up_exp_bytes,
              st->host_up_w + static_cast<size_t>(exp) * st->host_up_exp_stride,
              st->up_exp_bytes, cudaMemcpyHostToDevice)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              st->gpu_down_bank + static_cast<size_t>(s) * st->down_exp_bytes,
              st->host_down_w + static_cast<size_t>(exp) * st->down_exp_bytes,
              st->down_exp_bytes, cudaMemcpyHostToDevice)));
          if (!slot_gu_sc.empty()) slot_gu_sc[static_cast<size_t>(s)] = st->host_gate_up_scales[static_cast<size_t>(exp)];
          if (!slot_dn_sc.empty()) slot_dn_sc[static_cast<size_t>(s)] = st->host_down_scales[static_cast<size_t>(exp)];
          if (s < st->core_slots) permanent_uploaded.push_back(exp);
        }
        if (!slot_gu_sc.empty()) {
          st->d_res_gate_up_scales = IAllocator::MakeUniquePtr<float>(alloc, slot_gu_sc.size(), false, nullptr);
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              st->d_res_gate_up_scales.get(), slot_gu_sc.data(),
              slot_gu_sc.size() * sizeof(float), cudaMemcpyHostToDevice)));
        }
        if (!slot_dn_sc.empty()) {
          st->d_res_down_scales = IAllocator::MakeUniquePtr<float>(alloc, slot_dn_sc.size(), false, nullptr);
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              st->d_res_down_scales.get(), slot_dn_sc.data(),
              slot_dn_sc.size() * sizeof(float), cudaMemcpyHostToDevice)));
        }
        const bool bounded_host_evict =
            plan.use_file_backing && plan.host_cache_slots < st->num_experts - st->core_slots;
        if (!permanent_uploaded.empty() && (!st->is_adaptive || st->vmm_resident_buf != nullptr || bounded_host_evict)) {
          onnxruntime::cuda::QMoESessionController::EvictUploadedHostPages(offload_source_desc_, permanent_uploaded);
        }
      }
    } else if (st->is_var_cptc) {
      // No expert fits the admitted budget, so every expert runs cold. Variable-rate launches still require non-null
      // per-slot pointer/bit tables; keep 1-entry placeholders that no route maps to (native_slots stays 0).
      st->d_slot_gate_ptrs = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, 1, false, nullptr);
      st->d_slot_up_ptrs = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, 1, false, nullptr);
      st->d_slot_down_ptrs = IAllocator::MakeUniquePtr<const uint8_t*>(alloc, 1, false, nullptr);
      st->d_slot_gate_bits = IAllocator::MakeUniquePtr<uint8_t>(alloc, 1, false, nullptr);
      st->d_slot_down_bits = IAllocator::MakeUniquePtr<uint8_t>(alloc, 1, false, nullptr);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(st->d_slot_gate_ptrs.get(), 0, sizeof(const uint8_t*))));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(st->d_slot_up_ptrs.get(), 0, sizeof(const uint8_t*))));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(st->d_slot_down_ptrs.get(), 0, sizeof(const uint8_t*))));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(st->d_slot_gate_bits.get(), 0, 1)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(st->d_slot_down_bits.get(), 0, 1)));
    }

    // Peer GPUs hold extra experts in plain device banks with their own slot-indexed per-expert scales. Shared-weight
    // groups keep slot-indexed state on the primary only, so those layers stay single-GPU. Variable-rate CPTC (141)
    // layers also stay single-GPU: peer banks use fixed max-size strides and the peer decode/prefill paths have no
    // per-expert rate metadata, so peer placements are ignored and those experts fall back to host/cold placement.
    st->peer_expert_to_slot.assign(static_cast<size_t>(st->num_experts), -1);
    st->peer_devices.clear();
    st->peer_device_id = -1;
    st->peer_resident_slots = 0;
    if (!plan.peers.empty() && !plan.part_of_shared_weight_group && !st->is_var_cptc &&
        st->resident_slots < st->num_experts) {
      std::vector<onnxruntime::moe_offload::MoeNodeExecutionPlan::PeerDevicePlan> eff_peers = plan.peers;
      if (eff_peers.size() > static_cast<size_t>(kMaxMoEPackedPeerDevices)) {
        eff_peers.resize(static_cast<size_t>(kMaxMoEPackedPeerDevices));
      }
      int prev_dev = -1;
      const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      auto restore_guard = gsl::finally([prev_dev, have_prev]() {
        if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
      });
      for (const auto& pplan : eff_peers) {
        if (pplan.device_id < 0 || pplan.device_id == st->device_id || pplan.resident_slots <= 0 ||
            pplan.initial_resident_experts.empty()) {
          continue;
        }
        const int p_idx = static_cast<int>(st->peer_devices.size());
        MoEPackedOffloadState::PeerDeviceState pd;
        pd.device_id = pplan.device_id;
        pd.slot_to_expert.reserve(static_cast<size_t>(pplan.resident_slots));
        for (int32_t exp : pplan.initial_resident_experts) {
          if (static_cast<int32_t>(pd.slot_to_expert.size()) >= pplan.resident_slots) break;
          if (exp >= 0 && exp < st->num_experts &&
              st->host_expert_to_slot[static_cast<size_t>(exp)] < 0 &&
              st->peer_expert_to_slot[static_cast<size_t>(exp)] < 0) {
            const int32_t pslot = static_cast<int32_t>(pd.slot_to_expert.size());
            st->peer_expert_to_slot[static_cast<size_t>(exp)] =
                onnxruntime::moe_offload::PackPeerDeviceSlot(p_idx, pslot);
            pd.slot_to_expert.push_back(exp);
          }
        }
        if (pd.slot_to_expert.empty()) continue;
        pd.resident_slots = static_cast<int32_t>(pd.slot_to_expert.size());
        ORT_RETURN_IF_ERROR(GetMoEPackedBf16KernelSupport(pd.device_id, pd.bf16_tc_supported));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(pd.device_id)));
        const size_t peer_gate_bytes = static_cast<size_t>(pd.resident_slots) * st->gate_exp_bytes;
        const size_t peer_up_bytes = static_cast<size_t>(pd.resident_slots) * st->up_exp_bytes;
        const size_t peer_down_bytes = static_cast<size_t>(pd.resident_slots) * st->down_exp_bytes;
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(
            reinterpret_cast<void**>(&pd.gpu_resident_buf), peer_gate_bytes + peer_up_bytes + peer_down_bytes)));
        // Owned by the state from here on, so the destructor frees it on a later error return.
        st->peer_devices.push_back(std::move(pd));
        auto& owned = st->peer_devices.back();
        owned.gpu_gate_bank = owned.gpu_resident_buf;
        owned.gpu_up_bank = owned.gpu_gate_bank + peer_gate_bytes;
        owned.gpu_down_bank = owned.gpu_up_bank + peer_up_bytes;
        for (int32_t ps = 0; ps < owned.resident_slots; ++ps) {
          const int32_t exp = owned.slot_to_expert[static_cast<size_t>(ps)];
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              owned.gpu_gate_bank + static_cast<size_t>(ps) * st->gate_exp_bytes,
              st->ColdGatePtr(exp), st->gate_exp_bytes, cudaMemcpyHostToDevice)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              owned.gpu_up_bank + static_cast<size_t>(ps) * st->up_exp_bytes,
              st->ColdUpPtr(exp), st->up_exp_bytes, cudaMemcpyHostToDevice)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
              owned.gpu_down_bank + static_cast<size_t>(ps) * st->down_exp_bytes,
              st->ColdDownPtr(exp), st->down_exp_bytes, cudaMemcpyHostToDevice)));
          st->expert_ema[static_cast<size_t>(exp)] =
              0.8f + 0.65f * (static_cast<float>(owned.resident_slots - ps) /
                              static_cast<float>(std::max(1, owned.resident_slots)));
        }
        auto upload_peer_scales = [&](const std::vector<float>& host_scales, float*& dst) -> Status {
          if (host_scales.empty()) return Status::OK();
          std::vector<float> slot_scales(static_cast<size_t>(owned.resident_slots));
          for (int32_t ps = 0; ps < owned.resident_slots; ++ps) {
            slot_scales[static_cast<size_t>(ps)] =
                host_scales[static_cast<size_t>(owned.slot_to_expert[static_cast<size_t>(ps)])];
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&dst), slot_scales.size() * sizeof(float))));
          return CUDA_CALL(cudaMemcpy(dst, slot_scales.data(), slot_scales.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
        };
        ORT_RETURN_IF_ERROR(upload_peer_scales(st->host_gate_up_scales, owned.d_gate_up_scales));
        ORT_RETURN_IF_ERROR(upload_peer_scales(st->host_down_scales, owned.d_down_scales));
        st->peer_resident_slots += owned.resident_slots;
      }
      if (!st->peer_devices.empty()) {
        st->peer_device_id = st->peer_devices[0].device_id;
      }
    }
    if (st->peer_resident_slots > 0) {
      st->d_peer_expert_to_slot =
          IAllocator::MakeUniquePtr<int32_t>(alloc, static_cast<size_t>(st->num_experts), false, nullptr);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
          st->d_peer_expert_to_slot.get(), st->peer_expert_to_slot.data(),
          static_cast<size_t>(st->num_experts) * sizeof(int32_t), cudaMemcpyHostToDevice)));
      // Peer residency is fixed at init; history-dependent promotions would make primary/peer output depend on prior
      // requests, so peer-backed layers keep a static primary placement.
      st->is_adaptive = false;
    }

    if (plan.use_file_backing &&
        plan.host_cache_slots < st->num_experts - st->core_slots - st->peer_resident_slots) {
      st->is_adaptive = false;
      st->is_evictable_host_expert.assign(static_cast<size_t>(st->num_experts), 0);
      const int32_t max_cold_to_evict = std::max<int32_t>(
          0, (st->num_experts - st->core_slots - st->peer_resident_slots) - plan.host_cache_slots);
      int32_t evicted_cnt = 0;
      // Peer-resident experts are excluded: they never stream from host while the peer holds them.
      auto is_permanent_core_expert = [&](int32_t exp) noexcept {
        const int32_t slot = st->host_expert_to_slot[static_cast<size_t>(exp)];
        return (slot >= 0 && slot < st->core_slots) || st->IsPeerResident(exp);
      };
      for (auto it = plan.ranked_experts.rbegin();
           it != plan.ranked_experts.rend() && evicted_cnt < max_cold_to_evict; ++it) {
        const int32_t exp = *it;
        if (exp < 0 || exp >= st->num_experts) continue;
        if (is_permanent_core_expert(exp) || st->is_evictable_host_expert[static_cast<size_t>(exp)] != 0) {
          continue;
        }
        st->is_evictable_host_expert[static_cast<size_t>(exp)] = 1;
        st->evictable_host_experts.push_back(exp);
        ++evicted_cnt;
      }
      for (int32_t exp = st->num_experts - 1; exp >= 0 && evicted_cnt < max_cold_to_evict; --exp) {
        if (is_permanent_core_expert(exp) || st->is_evictable_host_expert[static_cast<size_t>(exp)] != 0) {
          continue;
        }
        st->is_evictable_host_expert[static_cast<size_t>(exp)] = 1;
        st->evictable_host_experts.push_back(exp);
        ++evicted_cnt;
      }
      if (!st->evictable_host_experts.empty()) {
        onnxruntime::cuda::QMoESessionController::EvictUploadedHostPages(offload_source_desc_, st->evictable_host_experts);
      }
    }

    st->d_expert_to_slot = IAllocator::MakeUniquePtr<int32_t>(alloc, static_cast<size_t>(st->num_experts), false, nullptr);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
        st->d_expert_to_slot.get(), st->host_expert_to_slot.data(),
        static_cast<size_t>(st->num_experts) * sizeof(int32_t), cudaMemcpyHostToDevice)));

    if (st->session_controller) {
      SharedMoEPackedPrimaryRegistry::Register(st->session_controller.get(), plan.layer_index, st);
    }

    // Allocate a 2-MiB huge-page Host-NUMA VMM complement (+6 swap spares) for standalone non-elastic cold layers when
    // physical RAM allows, enabling zero-memcpy PCIe DMA during prefill & async promotion.
    bool allow_host_vmm = !plan.part_of_shared_weight_group && st->core_slots == st->resident_slots &&
                          st->evictable_host_experts.empty() && st->resident_slots < st->num_experts;
    // Host VMM uses a fixed maximum stride for each projection even for variable-rate experts.
    const size_t hvmm_slot_bytes = st->gate_exp_bytes + st->up_exp_bytes + st->down_exp_bytes;
    const int32_t cold_cnt = st->num_experts - st->resident_slots;
    const int32_t hvmm_slots = cold_cnt + 6;
    const size_t hvmm_bytes = static_cast<size_t>(hvmm_slots) * hvmm_slot_bytes;
#if defined(_WIN32)
    if (allow_host_vmm && GetEnvironmentVar("ORT_MOE_PACKED_ENABLE_HOST_VMM") != "1") {
      // On Windows, pinning a host complement larger than half of physical RAM starves mapped engrams, WDDM, and
      // subsequent allocations (causing model-load OOMs on 64 GiB hosts with 70+ GiB GGUF+PLE models).
      const size_t est_layers = st->session_controller
                                    ? std::max<size_t>(1, st->session_controller->NumOffloadNodes())
                                    : size_t{1};
      const uint64_t est_total_hvmm = static_cast<uint64_t>(hvmm_bytes) * est_layers;
      MEMORYSTATUSEX hvmm_ms{};
      hvmm_ms.dwLength = sizeof(hvmm_ms);
      if (GlobalMemoryStatusEx(&hvmm_ms) && est_total_hvmm > (hvmm_ms.ullTotalPhys / 2)) {
        allow_host_vmm = false;
      }
    }
#endif
    if (allow_host_vmm) {
      if (uint8_t* hvmm_buf = HostVmmSlabPool::Instance().SubAlloc(GetDeviceId(), hvmm_bytes)) {
        uint8_t* hvmm_up = hvmm_buf + static_cast<size_t>(hvmm_slots) * st->gate_exp_bytes;
        uint8_t* hvmm_down = hvmm_up + static_cast<size_t>(hvmm_slots) * st->up_exp_bytes;
        const auto slot_at = [&](size_t slot) {
          return MoEPackedOffloadState::HostSlot{hvmm_buf + slot * st->gate_exp_bytes,
                                                 hvmm_up + slot * st->up_exp_bytes,
                                                 hvmm_down + slot * st->down_exp_bytes};
        };
        st->host_slots.resize(st->num_experts);
        st->free_host_slots.reserve(hvmm_slots);
        std::vector<int32_t> cold_list;
        cold_list.reserve(static_cast<size_t>(cold_cnt));
        for (int32_t e = 0; e < st->num_experts; ++e) {
          if (st->host_expert_to_slot[static_cast<size_t>(e)] < 0) {
            st->host_slots[e] = slot_at(cold_list.size());
            cold_list.push_back(e);
          }
        }
        for (int32_t hs = static_cast<int32_t>(cold_list.size()); hs < hvmm_slots; ++hs) {
          st->free_host_slots.push_back(slot_at(hs));
        }
        const int n_cold = static_cast<int>(cold_list.size());
        MoEPackedParallelPool::Instance().ParallelFor(st->cpu_threads, n_cold * 3, [&](int task_idx) {
          const int hs = task_idx / 3;
          const int part = task_idx - hs * 3;
          const int32_t e = cold_list[static_cast<size_t>(hs)];
          const auto slot = st->GetHostSlot(e);
          if (part == 0) {
            const uint8_t* src = st->is_var_cptc ? (st->host_gate_w + st->var_host_gate_off[static_cast<size_t>(e)])
                                                 : (st->host_gate_w + static_cast<size_t>(e) * st->host_gate_exp_stride);
            std::memcpy(slot.gate, src, st->ExpertGateBytes(e));
          } else if (part == 1) {
            const uint8_t* src = st->is_var_cptc ? (st->host_up_w + st->var_host_up_off[static_cast<size_t>(e)])
                                                 : (st->host_up_w + static_cast<size_t>(e) * st->host_up_exp_stride);
            std::memcpy(slot.up, src, st->ExpertUpBytes(e));
          } else {
            const uint8_t* src = st->is_var_cptc ? (st->host_down_w + st->var_host_down_off[static_cast<size_t>(e)])
                                                 : (st->host_down_w + static_cast<size_t>(e) * st->down_exp_bytes);
            std::memcpy(slot.down, src, st->ExpertDownBytes(e));
          }
        });
        if (!st->is_var_cptc && st->host_gate_exp_stride == st->gate_exp_bytes) {
          onnxruntime::cuda::QMoESessionController::EvictUploadedHostPages(offload_source_desc_, cold_list);
        }
      }
    }

    if (!st->is_var_cptc && !plan.part_of_shared_weight_group && st->core_slots == st->resident_slots &&
        st->evictable_host_experts.empty() && st->resident_slots < st->num_experts &&
        st->host_gate_exp_stride == st->gate_exp_bytes && st->host_up_exp_stride == st->up_exp_bytes) {
      const std::string uva_env = GetEnvironmentVar("ORT_MOE_PACKED_UVA_SHARE");
      int req_uva_share = 0;
      if (!uva_env.empty()) {
        req_uva_share = std::clamp(std::atoi(uva_env.c_str()), 0, 256);
      }
      st->is_host_pinned_cold.assign(static_cast<size_t>(st->num_experts), 0);
      std::vector<const uint8_t*> h_uva_gate(static_cast<size_t>(st->num_experts), nullptr);
      std::vector<const uint8_t*> h_uva_up(static_cast<size_t>(st->num_experts), nullptr);
      std::vector<const uint8_t*> h_uva_down(static_cast<size_t>(st->num_experts), nullptr);

      auto register_whole_bank_inward = [&](const uint8_t* bank_base, size_t exp_bytes,
                                            std::vector<const uint8_t*>& out_uva) {
        constexpr uintptr_t kPageMask = ~uintptr_t{4095};
        const uintptr_t raw0 = reinterpret_cast<uintptr_t>(bank_base);
        const uintptr_t raw1 = reinterpret_cast<uintptr_t>(bank_base + static_cast<size_t>(st->num_experts) * exp_bytes);
        const uintptr_t p0 = (raw0 + 4095u) & kPageMask;
        const uintptr_t p1 = raw1 & kPageMask;
        if (p1 <= p0) return;
        uintptr_t dev_p0 = 0;
        if (!MoEPackedColdUvaRegistry::Instance().AcquireSpan(p0, p1, &dev_p0)) {
          return;
        }
        st->registered_cold_spans.emplace_back(p0, p1);
        for (int e = 0; e < st->num_experts; ++e) {
          if (st->host_expert_to_slot[static_cast<size_t>(e)] >= 0) continue;
          const uintptr_t e0 = reinterpret_cast<uintptr_t>(bank_base + static_cast<size_t>(e) * exp_bytes);
          const uintptr_t e1 = e0 + exp_bytes;
          if (e0 >= p0 && e1 <= p1) {
            out_uva[static_cast<size_t>(e)] = reinterpret_cast<const uint8_t*>(dev_p0 + (e0 - p0));
          }
        }
      };

      register_whole_bank_inward(st->host_gate_w, st->gate_exp_bytes, h_uva_gate);
      register_whole_bank_inward(st->host_up_w, st->up_exp_bytes, h_uva_up);
      register_whole_bank_inward(st->host_down_w, st->down_exp_bytes, h_uva_down);

      int full_uva_cnt = 0;
      for (int e = 0; e < st->num_experts; ++e) {
        if (h_uva_gate[static_cast<size_t>(e)] != nullptr &&
            h_uva_up[static_cast<size_t>(e)] != nullptr &&
            h_uva_down[static_cast<size_t>(e)] != nullptr) {
          st->is_host_pinned_cold[static_cast<size_t>(e)] = 1;
          ++full_uva_cnt;
        } else {
          h_uva_gate[static_cast<size_t>(e)] = nullptr;
          h_uva_up[static_cast<size_t>(e)] = nullptr;
          h_uva_down[static_cast<size_t>(e)] = nullptr;
        }
      }
      if (full_uva_cnt > 0 && req_uva_share > 0) {
        const size_t ptr_arr_bytes = static_cast<size_t>(st->num_experts) * sizeof(const uint8_t*);
        st->d_uva_ptrs_buf = IAllocator::MakeUniquePtr<uint8_t>(alloc, 3 * ptr_arr_bytes, false, nullptr);
        uint8_t* p_buf = st->d_uva_ptrs_buf.get();
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(p_buf, h_uva_gate.data(), ptr_arr_bytes, cudaMemcpyHostToDevice)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(p_buf + ptr_arr_bytes, h_uva_up.data(), ptr_arr_bytes, cudaMemcpyHostToDevice)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(p_buf + 2 * ptr_arr_bytes, h_uva_down.data(), ptr_arr_bytes, cudaMemcpyHostToDevice)));
        st->d_uva_gate_ptrs = reinterpret_cast<const uint8_t* const*>(p_buf);
        st->d_uva_up_ptrs = reinterpret_cast<const uint8_t* const*>(p_buf + ptr_arr_bytes);
        st->d_uva_down_ptrs = reinterpret_cast<const uint8_t* const*>(p_buf + 2 * ptr_arr_bytes);
        st->uva_share_256 = req_uva_share;
      }
    }
  }
  // Release any shared prefill staging buffers retained by an earlier session on this device before reserving pinned
  // memory for the new session.
  {
    auto& wave_staging = MoEPackedSharedPrefillWaveStaging::ForDevice(GetDeviceId());
    std::lock_guard<std::mutex> wave_lk(wave_staging.mu);
    auto sess_pinned = st->session_controller ? st->session_controller->PinnedBudget() : nullptr;
    if (wave_staging.bank_bytes > 0 && wave_staging.bank_session_pinned_budget != sess_pinned) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
      wave_staging.FreeBanks();
    }
    if (wave_staging.pinned_route_cap > 0 && wave_staging.route_session_pinned_budget != sess_pinned) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
      ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
      wave_staging.FreePinnedRouteBuffers();
    }
  }

  // Only allocate persistent decode workspace and mapped pinned doorbell state when this node can execute hybrid CPU
  // decode. Fully GPU-resident and CPU-disabled plans need no decode doorbell buffers, except that fully resident
  // layers in a session-controlled offload session need them for active-row CUDA graph replay; that path only runs
  // while a graph is being captured, so skip the workspace when CUDA graphs cannot be enabled.
  const MoEPackedOffloadState* owner_st = st->EffectiveOwner();
  const int32_t min_res_slots = std::min(owner_st->resident_slots, owner_st->core_slots);
  const bool want_hybrid_decode =
      ((plan.enable_hybrid_cpu_decode && st->cpu_execution_enabled) ||
       (min_res_slots >= st->num_experts && st->session_controller != nullptr &&
        MoEPackedGraphCaptureMayBeEnabled(Info()))) &&
      policy.async_max_tokens > 0 &&
      st->hidden_size <= kMoEPackedMaxHiddenSize;
  if (want_hybrid_decode) {
#if ORT_MOE_PACKED_CPU_X86_64
    if (st->HasHostVmm() && st->num_experts <= 512) {
      const auto raw = GetEnvironmentVar("ORT_MOE_PACKED_TEMPORAL_PREFETCH");
      int count = 0;
      if (!raw.empty() && TryParseStringWithClassicLocale(raw, count)) {
        st->temporal_prefetch_count = std::clamp(count, 0, static_cast<int>(st->warmed_experts.size()));
        if (st->temporal_prefetch_count) st->recent_cold.resize(st->num_experts);
      }
    }
#endif
    // Restrict loans to GPU-backed, adaptive layers whose evictions have a pinned host destination.
    if (settings_.cross_layer && st->is_adaptive && st->resident_slots < st->num_experts &&
        st->vmm_weights && st->session_controller && st->HasHostVmm() && st->resident_slots > 32 &&
        st->num_experts <= 512 && st->tail_sub_threshold == 0.0f && st->min_expert_weight == 0.0f) {
      const size_t extra_slots = static_cast<size_t>(st->num_experts - st->resident_slots);
      st->slot_to_expert.resize(st->num_experts, -1);
      st->borrowed_slots.resize(extra_slots);
      st->borrowed_weights.resize(extra_slots);
      st->d_borrowed_weights = IAllocator::MakeUniquePtr<MoEPackedSlotWeights>(alloc, extra_slots, false, nullptr);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(
          st->d_borrowed_weights.get(), 0, extra_slots * sizeof(MoEPackedSlotWeights))));
      st->share_host_spares = settings_.pooled_host_spares;
    }
    size_t decode_ws_bytes = 0;
    decode_ws_bytes += AlignUp256(sizeof(int));
    decode_ws_bytes += AlignUp256(sizeof(int));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(float));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(MoEPackedTile));
    decode_ws_bytes += AlignUp256(sizeof(int));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(MoEPackedTile));
    decode_ws_bytes += AlignUp256(sizeof(int));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * st->inter_size * sizeof(T));
    decode_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * st->hidden_size * sizeof(T));
    st->d_decode_ws = IAllocator::MakeUniquePtr<uint8_t>(alloc, decode_ws_bytes, false, nullptr);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemset(st->d_decode_ws.get(), 0, decode_ws_bytes)));
    if (!st->peer_devices.empty() && st->peer_resident_slots > 0) {
      size_t peer_ws_bytes = 0;
      peer_ws_bytes += AlignUp256(sizeof(int));           // d_peer_last_seq
      peer_ws_bytes += AlignUp256(sizeof(int));           // d_peer_count
      peer_ws_bytes += AlignUp256(sizeof(unsigned int));  // d_peer_arrive
      peer_ws_bytes += AlignUp256(sizeof(int));           // d_num_tiles
      peer_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
      peer_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(float));
      peer_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
      peer_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(MoEPackedTile));
      peer_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRows) * kMoEPackedMaxHiddenSize * sizeof(T));
      peer_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * st->inter_size * sizeof(T));
      peer_ws_bytes += AlignUp256(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * st->hidden_size * sizeof(T));

      int prev_dev = -1;
      const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      for (auto& pd : st->peer_devices) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(pd.device_id)));
        cudaError_t pm_err = cudaMalloc(reinterpret_cast<void**>(&pd.d_decode_ws), peer_ws_bytes);
        if (pm_err == cudaSuccess) {
          pm_err = cudaMemset(pd.d_decode_ws, 0, peer_ws_bytes);
        }
        if (pm_err != cudaSuccess) {
          if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
          return CUDA_CALL(pm_err);
        }
      }
      if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
    }

    // Allocate before capture and after the peer workspaces, which the mapped doorbell setup queries.
    ORT_RETURN_IF_ERROR(st->TryAllocateDecodePinned(policy.pinned_bytes));
  }

  if (st->session_controller) {
    st->invocation = std::make_shared<onnxruntime::cuda::QMoEInvocationRecord>();
    st->invocation->layer_index = plan.layer_index;
    st->invocation->node_name = offload_source_desc_.stable_node_id;
    // Keep run controls and the session's overlap guard alive until the doorbell and GPU work finish. Graph replay
    // skips ComputeInternal, so register its stream through the controller hook as well.
    st->session_controller->RegisterGraphReplayHook(
        this,
        [weak_state = std::weak_ptr<MoEPackedOffloadState>(st)](cudaStream_t stream) -> Status {
          if (auto state = weak_state.lock()) {
            ORT_RETURN_IF(state->residency_publish_failed.load(std::memory_order_acquire),
                          "MoEPacked residency table is invalid; recreate the session");
            state->RegisterInvocation(stream);
            if (state->session_controller) {
              ORT_RETURN_IF_ERROR(
                  MoEPackedDecodePromoManager::Instance().BeforeRun(state->session_controller.get(), stream,
                                                                    /*allow_async=*/true));
            }
          }
          return Status::OK();
        },
        [weak_state = std::weak_ptr<MoEPackedOffloadState>(st)](cudaStream_t stream, bool /*sync_stream*/) -> Status {
          if (auto state = weak_state.lock()) {
            if (state->session_controller) {
              ORT_RETURN_IF_ERROR(
                  MoEPackedDecodePromoManager::Instance().AfterRun(state->session_controller.get(), stream));
            }
          }
          return Status::OK();
        });
    st->session_controller->RegisterOffloadNode();
  }
  MoEPackedDecodePromoManager::Instance().Register(st.get());
  MoEPackedDoorbellService::Instance().Register(st.get(), want_hybrid_decode);
  // After Register, so that the CPU pool's shutdown when the last live state goes cannot drop this request.
  MoEPackedParallelPool::Instance().RequestSpinUs(st->cpu_threads, settings_.cpu_spin_us);
#if defined(_WIN32)
  if (st->IsDirectFileMapped()) {
    std::lock_guard<std::mutex> lk(g_moepacked_mapped_layers_mu);
    g_moepacked_mapped_layers[{st->session_controller.get(), st->layer_index}] = st.get();
  }
#endif
  offload_state_ = std::move(st);
  return Status::OK();
}

template <typename T>
bool MoEPacked<T>::HasElasticSlab() const noexcept {
  return offload_state_ ? offload_state_->HasElasticSlab() : false;
}

template <typename T>
Status MoEPacked<T>::TryEvictElasticBytes(size_t target_bytes_to_free, size_t& out_freed) noexcept {
  out_freed = 0;
  return offload_state_ ? offload_state_->TryEvictElasticBytes(target_bytes_to_free, out_freed) : Status::OK();
}

template <typename T>
Status MoEPacked<T>::TryRestoreElasticBytes(size_t& out_restored) noexcept {
  out_restored = 0;
  return offload_state_ ? offload_state_->TryRestoreElasticBytes(out_restored) : Status::OK();
}

template <typename T>
size_t MoEPacked<T>::EvictElasticBytes(size_t target_bytes_to_free) noexcept {
  return offload_state_ ? offload_state_->EvictElasticBytes(target_bytes_to_free) : 0;
}

template <typename T>
size_t MoEPacked<T>::RestoreElasticBytes() noexcept {
  return offload_state_ ? offload_state_->RestoreElasticBytes() : 0;
}

template <typename T>
size_t MoEPacked<T>::CurrentElasticEvictedBytes() const noexcept {
  return offload_state_ ? offload_state_->CurrentElasticEvictedBytes() : 0;
}

template <typename T>
int MoEPacked<T>::NumPeerDevices() const noexcept {
  return (offload_state_ && offload_state_->HasPeerDecodeActive())
             ? static_cast<int>(offload_state_->peer_devices.size())
             : 0;
}

template <typename T>
bool MoEPacked<T>::HasPeerDecode() const noexcept {
  return offload_state_ && offload_state_->HasPeerDecodeActive();
}

template <typename T>
int MoEPacked<T>::PeerDeviceId(int peer_idx) const noexcept {
  if (!offload_state_ || peer_idx < 0 ||
      static_cast<size_t>(peer_idx) >= offload_state_->peer_devices.size()) {
    return -1;
  }
  return offload_state_->peer_devices[static_cast<size_t>(peer_idx)].device_id;
}

template <typename T>
Status MoEPacked<T>::RecordPeerDecodeStep(int peer_idx, void* peer_stream, int num_rows,
                                          const volatile int32_t* cancel_flag) {
  if (!offload_state_ || !offload_state_->HasPeerDecodeActive() || num_rows <= 0 ||
      peer_idx < 0 || static_cast<size_t>(peer_idx) >= offload_state_->peer_devices.size()) {
    return Status::OK();
  }
  MoEPackedOffloadState& st = *offload_state_;
  const auto& pd = st.peer_devices[static_cast<size_t>(peer_idx)];
  ORT_RETURN_IF_NOT(pd.d_primary_pinned_on_peer != nullptr && pd.d_peer_pinned_on_peer != nullptr,
                    "MoEPacked peer decode pinned pointers are not mapped.");
  MoEPackedParams p{};
  p.num_rows = num_rows;
  p.num_experts = st.num_experts;
  p.hidden_size = st.hidden_size;
  p.inter_size = st.inter_size;
  p.k = st.k;
  p.normalize_routing_weights = st.normalize_routing_weights;
  p.bf16_tc_supported = pd.bf16_tc_supported;
  p.situ_activation = st.situ_activation;
  p.situ_beta = st.situ_beta;
  p.situ_linear_beta = st.situ_linear_beta;
  p.relu_squared = st.relu_squared;
  p.relu2_softcap = st.relu2_softcap;
  p.gate_type = st.gate_type;
  p.up_type = st.up_type;
  p.down_type = st.down_type;
  p.gate_row_bytes = static_cast<int64_t>(st.gate_row_bytes);
  p.up_row_bytes = static_cast<int64_t>(st.up_row_bytes);
  p.down_row_bytes = static_cast<int64_t>(st.down_row_bytes);
  p.gate_up_scales = pd.d_gate_up_scales;
  p.down_scales = pd.d_down_scales;

  return LaunchMoEPackedPeerDecodeStepCuda(
      static_cast<cudaStream_t>(peer_stream),
      st.is_bf16,
      pd.gpu_gate_bank,
      pd.gpu_up_bank,
      pd.gpu_down_bank,
      pd.resident_slots,
      p,
      pd.d_decode_ws,
      pd.d_primary_pinned_on_peer,
      pd.d_peer_pinned_on_peer,
      cancel_flag);
}

template <typename T>
int MoEPacked<T>::LaunchDeferredFinalizeStatic(void* ctx, cudaStream_t stream, void* /*shared_out_ptr*/, int /*trigger*/) {
  auto* self = static_cast<MoEPacked<T>*>(ctx);
  if (!self || !self->offload_state_) return -1;
  MoEPackedOffloadState& st = *self->offload_state_;
  Status s = LaunchMoEPackedDeferredFinalizeCuda(
      stream,
      std::is_same_v<T, BFloat16>,
      st.deferred_num_rows,
      st.hidden_size,
      st.inter_size,
      st.k,
      st.d_decode_ws.get(),
      st.d_decode_pinned,
      st.deferred_num_peers,
      st.deferred_num_peers > 0 ? st.d_peer_decode_pinned_primary : nullptr,
      st.deferred_output);
  return s.IsOK() ? 0 : -1;
}

template <typename T>
Status MoEPacked<T>::ComputeInternal(OpKernelContext* context) const {
  if (settings_.l2_prefetch) {
    auto& registry = decode_l2_prefetch::Registry::Instance();
    registry.NoteMoeLayer(GetSessionKey(), this);
    // Creates the side stream during the first (uncaptured) run; graph capture prohibits it.
    static_cast<void>(registry.LaneFor(GetSessionKey(), Stream(context)));
    CUDA_RETURN_IF_ERROR(registry.JoinPending(GetSessionKey(), Stream(context)));
  }
  const Tensor* input = context->Input<Tensor>(0);
  const Tensor* router_probs = context->Input<Tensor>(1);
  const Tensor* gate_w = context->Input<Tensor>(2);
  const Tensor* up_w = context->Input<Tensor>(3);
  const Tensor* down_w = context->Input<Tensor>(4);
  const Tensor* router_weights = context->InputCount() > 5 ? context->Input<Tensor>(5) : nullptr;
  const Tensor* gate_up_scales = context->InputCount() > 6 ? context->Input<Tensor>(6) : nullptr;
  const Tensor* down_scales = context->InputCount() > 7 ? context->Input<Tensor>(7) : nullptr;
  const Tensor* router_bias = context->InputCount() > 8 ? context->Input<Tensor>(8) : nullptr;
  const bool relu_squared = activation_type_ == "relu2";
  const bool situ_activation = activation_type_ == "situ";
  const bool sigmoid_routing = routing_type_ == "sigmoid";
  const bool fused_gate_up = !relu_squared && (up_w == nullptr);
  ORT_RETURN_IF_NOT(input && router_probs && gate_w && down_w,
                    "MoEPacked requires input, router_probs, gate and down weights");
  ORT_RETURN_IF_NOT((router_probs->IsDataType<float>() || router_probs->DataType() == input->DataType()) &&
                        (!router_weights || router_weights->DataType() == router_probs->DataType()),
                    "MoEPacked routing tensors must share FP32 or the activation type");
  ORT_RETURN_IF_NOT(router_weights || sigmoid_routing || k_ <= 16, "MoEPacked softmax routing requires k <= 16");
  ORT_RETURN_IF_NOT(router_weights || sigmoid_routing || (routed_scaling_factor_ == 1.0f && routing_epsilon_ == 0.0f),
                    "MoEPacked routed_scaling_factor and routing_epsilon require router_weights or sigmoid routing");
  ORT_RETURN_IF_NOT(!relu_squared || !up_w,
                    "MoEPacked relu2 requires omitted up weights");
  ORT_RETURN_IF(!relu_squared && !fused_gate_up && !has_up_type_,
                "MoEPacked swiglu requires up_type when separate up weights are provided");
  ORT_RETURN_IF((router_weights || (offload_state_ == nullptr)) &&
                    (gate_w->Location().device.Type() == OrtDevice::CPU ||
                     (up_w && up_w->Location().device.Type() == OrtDevice::CPU) ||
                     down_w->Location().device.Type() == OrtDevice::CPU),
                "MoEPacked CPU expert weights require an admitted MoE offload plan (router_weights unsupported)");
  ORT_RETURN_IF(relu_squared && offload_state_ != nullptr && !gguf_quant::IsCptcVarType(gate_type_),
                "MoEPacked relu2 expert offload requires CPTC_INT8_VAR weights");

  const auto& in_shape = input->Shape();
  const auto& gw_shape = gate_w->Shape();
  const auto& dw_shape = down_w->Shape();
  const bool is_var_cptc = gguf_quant::IsCptcVarType(gate_type_);

  ORT_RETURN_IF_NOT(in_shape.NumDimensions() >= 2, "MoEPacked input must have rank >= 2");

  const size_t last_axis = in_shape.NumDimensions() - 1;
  const int64_t hidden_size = in_shape[last_axis];
  const int64_t num_rows = in_shape.SizeToDimension(last_axis);
  int64_t num_experts = 0;
  int64_t inter_size = 0;
  int64_t exp_gate_rb = 0;
  int64_t exp_up_rb = 0;
  int64_t exp_down_rb = 0;
  const bool is_exl3 = gguf_quant::IsTrellisMoEAnyType(gate_type_);
  constexpr bool is_bf16 = std::is_same_v<T, BFloat16>;

  IAllocatorUniquePtr<const uint8_t*> dyn_var_g_ptrs;
  IAllocatorUniquePtr<const uint8_t*> dyn_var_u_ptrs;
  IAllocatorUniquePtr<const uint8_t*> dyn_var_d_ptrs;
  IAllocatorUniquePtr<uint8_t> dyn_var_g_bits;
  IAllocatorUniquePtr<uint8_t> dyn_var_d_bits;
  const uint8_t* const* active_var_g_ptrs = nullptr;
  const uint8_t* const* active_var_u_ptrs = nullptr;
  const uint8_t* const* active_var_d_ptrs = nullptr;
  const uint8_t* active_var_g_bits = nullptr;
  const uint8_t* active_var_d_bits = nullptr;

  if (is_var_cptc) {
    if (relu_squared && up_w == nullptr) up_w = gate_w;  // single FC1 projection; see the constructor
    ORT_RETURN_IF_NOT(up_w != nullptr && gw_shape.NumDimensions() == 1 &&
                          up_w->Shape().NumDimensions() == 1 && dw_shape.NumDimensions() == 1,
                      "MoEPacked CPTC_INT8_VAR requires separate 1D uint8 gate, up, and down weight containers");
    if (offload_state_ != nullptr) {
      num_experts = offload_state_->num_experts;
      inter_size = offload_state_->inter_size;
      ORT_RETURN_IF_NOT(hidden_size == offload_state_->hidden_size,
                        "MoEPacked CPTC_INT8_VAR input hidden_size mismatch");
    } else if (d_var_gate_ptrs_ != nullptr &&
               gate_w->Data<uint8_t>() == var_cached_gate_base_ &&
               up_w->Data<uint8_t>() == var_cached_up_base_ &&
               down_w->Data<uint8_t>() == var_cached_down_base_) {
      num_experts = var_num_experts_;
      inter_size = var_inter_size_;
      ORT_RETURN_IF_NOT(hidden_size == var_hidden_size_,
                        "MoEPacked CPTC_INT8_VAR input hidden_size mismatch");
      active_var_g_ptrs = d_var_gate_ptrs_.get();
      active_var_u_ptrs = d_var_up_ptrs_.get();
      active_var_d_ptrs = d_var_down_ptrs_.get();
      active_var_g_bits = d_var_gate_bits_.get();
      active_var_d_bits = d_var_down_bits_.get();
    } else {
      // Dynamic (non-constant) runtime input tensors: parse headers and build transient scratch pointer/bits tables.
      // Header parsing needs synchronous D2H/H2D copies, which are illegal while the stream is being captured.
      cudaStream_t strm = Stream(context);
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamIsCapturing(strm, &capture_status)));
      ORT_RETURN_IF_NOT(capture_status == cudaStreamCaptureStatusNone,
                        "MoEPacked CPTC_INT8_VAR weights must be constant initializers when CUDA graph capture is "
                        "enabled; dynamic container inputs require synchronous header reads");
      ParsedVarCptcMeta meta{};
      ORT_RETURN_IF_ERROR(ParseVarCptcTriple(*gate_w, *up_w, *down_w, meta, strm));
      num_experts = meta.num_experts;
      inter_size = meta.inter_size;
      ORT_RETURN_IF_NOT(hidden_size == meta.hidden_size,
                        "MoEPacked CPTC_INT8_VAR input hidden_size mismatch");
      const size_t n_e = static_cast<size_t>(meta.num_experts);
      std::vector<const uint8_t*> h_g(n_e), h_u(n_e), h_d(n_e);
      std::vector<uint8_t> h_gb(n_e), h_db(n_e);
      const uint8_t* g_base = gate_w->Data<uint8_t>();
      const uint8_t* u_base = up_w->Data<uint8_t>();
      const uint8_t* d_base = down_w->Data<uint8_t>();
      for (size_t e = 0; e < n_e; ++e) {
        h_g[e] = g_base + meta.gate_entries[e].byte_offset;
        h_u[e] = u_base + meta.up_entries[e].byte_offset;
        h_d[e] = d_base + meta.down_entries[e].byte_offset;
        h_gb[e] = meta.gate_entries[e].bits_code;
        h_db[e] = meta.down_entries[e].bits_code;
      }
      dyn_var_g_ptrs = GetScratchBuffer<const uint8_t*>(n_e, GetComputeStream(context));
      dyn_var_u_ptrs = GetScratchBuffer<const uint8_t*>(n_e, GetComputeStream(context));
      dyn_var_d_ptrs = GetScratchBuffer<const uint8_t*>(n_e, GetComputeStream(context));
      dyn_var_g_bits = GetScratchBuffer<uint8_t>(n_e, GetComputeStream(context));
      dyn_var_d_bits = GetScratchBuffer<uint8_t>(n_e, GetComputeStream(context));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(dyn_var_g_ptrs.get(), h_g.data(), n_e * sizeof(const uint8_t*), cudaMemcpyHostToDevice, strm)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(dyn_var_u_ptrs.get(), h_u.data(), n_e * sizeof(const uint8_t*), cudaMemcpyHostToDevice, strm)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(dyn_var_d_ptrs.get(), h_d.data(), n_e * sizeof(const uint8_t*), cudaMemcpyHostToDevice, strm)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(dyn_var_g_bits.get(), h_gb.data(), n_e, cudaMemcpyHostToDevice, strm)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(dyn_var_d_bits.get(), h_db.data(), n_e, cudaMemcpyHostToDevice, strm)));
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamSynchronize(strm)));
      active_var_g_ptrs = dyn_var_g_ptrs.get();
      active_var_u_ptrs = dyn_var_u_ptrs.get();
      active_var_d_ptrs = dyn_var_d_ptrs.get();
      active_var_g_bits = dyn_var_g_bits.get();
      active_var_d_bits = dyn_var_d_bits.get();
    }
    ORT_RETURN_IF_NOT(num_rows >= 0 && num_experts >= k_ && num_experts <= 512 &&
                          hidden_size > 0 && inter_size > 0 &&
                          (hidden_size % 128) == 0 && (inter_size % 128) == 0 &&
                          hidden_size <= kMoEPackedMaxHiddenSize && inter_size <= kMoEPackedMaxHiddenSize,
                      "MoEPacked CPTC_INT8_VAR invalid dimensions");
    ORT_RETURN_IF_NOT(router_probs->Shape() == TensorShape({num_rows, num_experts}),
                      "MoEPacked router_probs must be [num_rows, num_experts]");
    ORT_RETURN_IF_NOT(!router_weights || router_weights->Shape() == router_probs->Shape(),
                      "MoEPacked router_weights must be [num_rows, num_experts]");
    ORT_RETURN_IF_NOT(!gate_up_scales || gate_up_scales->Shape() == TensorShape({num_experts}),
                      "MoEPacked gate_up_scales must be [num_experts]");
    ORT_RETURN_IF_NOT(!down_scales || down_scales->Shape() == TensorShape({num_experts}),
                      "MoEPacked down_scales must be [num_experts]");
    ORT_RETURN_IF_NOT(!router_bias ||
                          (sigmoid_routing && router_weights == nullptr &&
                           router_bias->Shape() == TensorShape({num_experts})),
                      "MoEPacked router_bias requires sigmoid routing without router_weights and shape [num_experts]");
  } else {
    ORT_RETURN_IF_NOT(gw_shape.NumDimensions() == 3 && dw_shape.NumDimensions() == 3 &&
                          (!up_w || up_w->Shape().NumDimensions() == 3),
                      "MoEPacked expert weights must be 3D [num_experts, out_dim, row_bytes]");

    num_experts = gw_shape[0];
    ORT_RETURN_IF_NOT(!fused_gate_up || (gw_shape[1] % 2 == 0 && up_type_ == gate_type_),
                      "MoEPacked fused gate_up weights must have even out_dim and matching gate_type/up_type");
    inter_size = fused_gate_up ? (gw_shape[1] / 2) : gw_shape[1];

    ORT_RETURN_IF_NOT(hidden_size > 0 && hidden_size <= kMoEPackedMaxDimension &&
                          inter_size > 0 && inter_size <= kMoEPackedMaxDimension,
                      "MoEPacked requires hidden_size and inter_size in 1..", kMoEPackedMaxDimension);
    ORT_RETURN_IF_NOT(num_rows >= 0, "MoEPacked requires a nonnegative row count");
    ORT_RETURN_IF_NOT(num_experts >= k_ && num_experts <= 512, "MoEPacked requires k <= num_experts <= 512");
    ORT_RETURN_IF_NOT(router_probs->Shape() == TensorShape({num_rows, num_experts}),
                      "MoEPacked router_probs must be [num_rows, num_experts]");
    ORT_RETURN_IF_NOT(!router_weights || router_weights->Shape() == router_probs->Shape(),
                      "MoEPacked router_weights must be [num_rows, num_experts]");
    ORT_RETURN_IF_NOT(!gate_up_scales || gate_up_scales->Shape() == TensorShape({num_experts}),
                      "MoEPacked gate_up_scales must be [num_experts]");
    ORT_RETURN_IF_NOT(!down_scales || down_scales->Shape() == TensorShape({num_experts}),
                      "MoEPacked down_scales must be [num_experts]");
    ORT_RETURN_IF_NOT(!router_bias ||
                          (sigmoid_routing && router_weights == nullptr &&
                           router_bias->Shape() == TensorShape({num_experts})),
                      "MoEPacked router_bias requires sigmoid routing without router_weights and shape [num_experts]");
    ORT_RETURN_IF_NOT((!up_w || up_w->Shape()[0] == num_experts) && dw_shape[0] == num_experts,
                      "MoEPacked expert count mismatch");
    ORT_RETURN_IF_NOT((!up_w || up_w->Shape()[1] == inter_size) && dw_shape[1] == hidden_size,
                      "MoEPacked expert inner/outer dimension mismatch");
    ORT_RETURN_IF_NOT(hidden_size > 0 && inter_size > 0 &&
                          (hidden_size % 32) == 0 && (inter_size % 32) == 0,
                      "MoEPacked requires hidden_size and inter_size to be multiples of 32");

    ORT_RETURN_IF_NOT(!is_exl3 || ((up_w != nullptr || relu_squared) && (hidden_size % 128) == 0 &&
                                   (inter_size % 128) == 0 && hidden_size <= kMoEPackedMaxHiddenSize &&
                                   inter_size <= kMoEPackedMaxHiddenSize),
                      "MoEPacked EXL3 experts require separate gate and up weights and hidden_size and inter_size that "
                      "are multiples of 128 up to ",
                      kMoEPackedMaxHiddenSize);
    exp_gate_rb =
        is_exl3 ? moe_packed_trellis_cpu::SlabRowBytes(static_cast<int>(gate_type_), hidden_size, inter_size)
                : gguf_quant::GgmlRowBytes(static_cast<int>(gate_type_), hidden_size);
    exp_up_rb =
        relu_squared ? exp_gate_rb
        : is_exl3    ? moe_packed_trellis_cpu::SlabRowBytes(static_cast<int>(up_type_), hidden_size, inter_size)
                     : gguf_quant::GgmlRowBytes(static_cast<int>(up_type_), hidden_size);
    exp_down_rb =
        is_exl3 ? moe_packed_trellis_cpu::SlabRowBytes(static_cast<int>(down_type_), inter_size, hidden_size)
                : gguf_quant::GgmlRowBytes(static_cast<int>(down_type_), inter_size);
    ORT_RETURN_IF_NOT(exp_gate_rb > 0 && exp_up_rb > 0 && exp_down_rb > 0 &&
                          gw_shape[2] == exp_gate_rb && (!up_w || up_w->Shape()[2] == exp_up_rb) &&
                          dw_shape[2] == exp_down_rb,
                      "MoEPacked expert weight row_bytes mismatch");
    ORT_RETURN_IF_NOT(PackedTensorBytesFit(num_rows, hidden_size, sizeof(T)) &&
                          PackedTensorBytesFit(num_rows, num_experts, router_probs->DataType()->Size()) &&
                          PackedTensorBytesFit(num_experts * gw_shape[1], exp_gate_rb, 1) &&
                          PackedTensorBytesFit(num_experts * inter_size, exp_up_rb, 1) &&
                          PackedTensorBytesFit(num_experts * hidden_size, exp_down_rb, 1),
                      "MoEPacked tensor byte size exceeds the supported address range");
  }

  // Hybrid CPU/GPU Offload path when weights were admitted on CPU by QMoESessionController
  if (offload_state_ != nullptr) {
    Tensor* output = context->Output(0, in_shape);
    if (num_rows == 0) return Status::OK();
    MoEPackedOffloadState& st = *offload_state_;
    MoEPackedOffloadState& owner = *st.EffectiveOwner();
    std::shared_lock<std::shared_mutex> run_lk(owner.evict_mu);
    ORT_RETURN_IF(owner.residency_publish_failed.load(std::memory_order_acquire),
                  "MoEPacked residency table is invalid; recreate the session");
    if (owner.host_vmm_prefault && !st.shared_primary) {
      HostVmmSlabPool::Instance().PrefaultOnce([&](int n, auto&& fn) {
        MoEPackedParallelPool::Instance().ParallelFor(st.cpu_threads, n, fn);
      });
      if (!owner.mapped_experts_warmed) {
        owner.mapped_experts_warmed = true;
        for (int e = 0; e < owner.num_experts && static_cast<size_t>(e) < owner.host_expert_to_slot.size(); ++e) {
          if (owner.host_expert_to_slot[static_cast<size_t>(e)] < 0 && !owner.IsPeerResident(e)) owner.WarmIfMapped(e);
        }
      }
    }
    st.RegisterInvocation(Stream(context));
    if (st.session_controller) {
      ORT_RETURN_IF_ERROR(
          MoEPackedDecodePromoManager::Instance().BeforeRun(st.session_controller.get(), Stream(context)));
    }
    // The session policy already resolved the ORT_QMOE_* environment fallbacks with config precedence and validation.
    const float min_expert_weight = st.min_expert_weight;
    const bool router_is_f32 = router_probs->IsDataType<float>();
    const float* d_router_bias = router_bias ? router_bias->Data<float>() : nullptr;
    auto fill_common_params = [&](MoEPackedParams& p) {
      p.num_experts = static_cast<int>(num_experts);
      p.hidden_size = static_cast<int>(hidden_size);
      p.inter_size = static_cast<int>(inter_size);
      p.k = static_cast<int>(k_);
      p.normalize_routing_weights = (normalize_routing_weights_ != 0);
      p.routed_scaling_factor = routed_scaling_factor_;
      p.routing_epsilon = routing_epsilon_;
      p.bf16_tc_supported = bf16_tc_supported_;
      p.situ_activation = situ_activation;
      p.relu_squared = relu_squared;
      p.relu2_softcap = relu2_softcap_;
      p.situ_beta = situ_beta_;
      p.situ_linear_beta = situ_linear_beta_;
      p.sigmoid_routing = sigmoid_routing;
      p.router_is_float = router_is_f32;
      p.router_bias = d_router_bias;
      p.gate_type = static_cast<int>(gate_type_);
      p.up_type = static_cast<int>(relu_squared ? gate_type_ : up_type_);
      p.down_type = static_cast<int>(down_type_);
      p.gate_row_bytes = exp_gate_rb;
      p.up_row_bytes = exp_up_rb;
      p.down_row_bytes = exp_down_rb;
    };

    const int64_t* d_active_rows = onnxruntime::cuda::CapturedDecodeActiveRows(Stream(context));
    const bool decode_shape = st.d_decode_ws != nullptr &&
                              num_rows <= offload_policy_.async_max_tokens &&
                              num_rows <= kMoEPackedMaxDecodeRows && num_rows * k_ <= kMoEPackedMaxDecodeRoutes &&
                              hidden_size <= kMoEPackedMaxHiddenSize;
    const auto ensure_decode_pinned = [&]() -> Status {
      if (st.h_decode_pinned != nullptr) return Status::OK();
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamIsCapturing(Stream(context), &capture)));
      ORT_RETURN_IF(capture != cudaStreamCaptureStatusNone,
                    "MoEPacked decode pinned buffers must be available before CUDA graph capture.");
      {
        auto& wave_staging = MoEPackedSharedPrefillWaveStaging::ForDevice(GetDeviceId());
        std::lock_guard<std::mutex> wave_lk(wave_staging.mu);
        ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
        ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
        wave_staging.FreeBanks();
        wave_staging.FreePinnedRouteBuffers();
      }
      return MoEPackedDoorbellService::Instance().EnsureDecodePinned(&st, offload_policy_.pinned_bytes);
    };
    // Fast pure-GPU path (both decode AND chunked prefill!) whenever all experts of this physical layer are resident
    // and no active_rows cap is attached (the hybrid decode path below honors d_active_rows).
    const int32_t occ_slots = owner.ActiveOccupiedSlots();
    if (occ_slots >= st.num_experts && min_expert_weight <= 0.0f && d_active_rows == nullptr) {
      // Prefill can release pinned decode state. Restore it during eager warm-up: the active-row
      // variant of this fully resident layer will need it when the graph captures.
      if (decode_shape && st.h_decode_pinned == nullptr && MoEPackedGraphCaptureMayBeEnabled(Info())) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamIsCapturing(Stream(context), &capture)));
        if (capture == cudaStreamCaptureStatusNone) {
          ORT_RETURN_IF_ERROR(ensure_decode_pinned());
        }
      }
      int64_t full_chunk_cap = std::min<int64_t>(num_rows, kMoEPackedMaxChunkRows);
      MoEPackedParams p{};
      fill_common_params(p);
      owner.SetResidentParams(p);
      p.gate_up_scales = owner.d_res_gate_up_scales.get();
      p.down_scales = owner.d_res_down_scales.get();
      p.expert_to_slot = owner.d_expert_to_slot.get();
      p.physical_slots = owner.active_physical_slots;

      size_t ws_bytes = 0;
      for (;;) {
        p.num_rows = static_cast<int>(full_chunk_cap);
        ORT_RETURN_IF_ERROR(GetMoEPackedWorkspaceBytes(p, sizeof(T), MoEPackedWorkspaceMode::FullDispatch, ws_bytes));
        if (offload_policy_.device_working_bytes == 0 ||
            ws_bytes <= static_cast<size_t>(offload_policy_.device_working_bytes) || full_chunk_cap <= 1) {
          break;
        }
        full_chunk_cap = (full_chunk_cap + 1) / 2;
      }
      ORT_RETURN_IF(offload_policy_.device_working_bytes > 0 &&
                        ws_bytes > static_cast<size_t>(offload_policy_.device_working_bytes),
                    "MoEPacked full-resident workspace (", ws_bytes,
                    " bytes for 1 row) exceeds session.moe.offload.device_working_bytes (",
                    offload_policy_.device_working_bytes, ").");
      auto workspace = GetScratchBuffer<uint8_t>(ws_bytes, GetComputeStream(context));
      if (!st.InWarmup()) {
        const uint64_t total_r = static_cast<uint64_t>(num_rows * k_);
        if (num_rows <= offload_policy_.async_max_tokens && num_rows <= kMoEPackedMaxDecodeRows) {
          st.decode_calls.fetch_add(1, std::memory_order_relaxed);
          st.decode_routes.fetch_add(total_r, std::memory_order_relaxed);
        } else {
          st.prefill_routes.fetch_add(total_r, std::memory_order_relaxed);
          st.prefill_hit_routes.fetch_add(total_r, std::memory_order_relaxed);
        }
      }
      const uint8_t* in_bytes_full = static_cast<const uint8_t*>(input->DataRaw());
      const uint8_t* rp_bytes_full = static_cast<const uint8_t*>(router_probs->DataRaw());
      uint8_t* out_bytes_full = static_cast<uint8_t*>(output->MutableDataRaw());
      const size_t rp_elem_bytes = router_probs->DataType()->Size();
      for (int64_t r0 = 0; r0 < num_rows; r0 += full_chunk_cap) {
        const int64_t chunk_rows = std::min<int64_t>(full_chunk_cap, num_rows - r0);
        MoEPackedParams cp = p;
        cp.num_rows = static_cast<int>(chunk_rows);
        const size_t in_off = SafeInt<size_t>(r0) * hidden_size * sizeof(T);
        const size_t rp_off = SafeInt<size_t>(r0) * num_experts * rp_elem_bytes;
        ORT_RETURN_IF_ERROR(LaunchMoEPackedCuda(
            Stream(context),
            is_bf16,
            in_bytes_full + in_off,
            rp_bytes_full + rp_off,
            owner.gpu_gate_bank,
            owner.gpu_up_bank,
            owner.gpu_down_bank,
            cp,
            workspace.get(),
            out_bytes_full + in_off));
      }
      return Status::OK();
    }

    // 1. Decode path (num_rows <= min(async_max_tokens, 16), CUDA-graph-capturable)
    if (decode_shape &&
        (st.cpu_execution_enabled || occ_slots >= st.num_experts) &&
        (occ_slots < st.num_experts || d_active_rows != nullptr)) {
      if (st.h_decode_pinned == nullptr) {
        ORT_RETURN_IF_ERROR(ensure_decode_pinned());
        ORT_RETURN_IF(st.h_decode_pinned == nullptr,
                      "MoEPacked persistent decode pinned buffer (", sizeof(MoEPackedDecodePinned),
                      " bytes) exceeds remaining session.moe.offload.pinned_bytes budget (",
                      offload_policy_.pinned_bytes, ").");
      }
      if (st.HasPeerDecodeActive()) {
        ORT_RETURN_IF_ERROR(st.EnsurePeerDecodePinnedMapped());
      }
      MoEPackedParams p{};
      fill_common_params(p);
      p.num_rows = static_cast<int>(num_rows);
      p.gate_up_scales = owner.d_res_gate_up_scales.get();
      p.down_scales = owner.d_res_down_scales.get();

      owner.SetResidentParams(p);
      MoEPackedL2Prefetch l2{};
      decode_l2_prefetch::Registry::Lane* lane = nullptr;
      if (settings_.l2_prefetch) {
        static const size_t budget = [&] {
          const int mb = ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_L2_PREFETCH_MB", 0);
          return mb > 0 ? static_cast<size_t>(mb) << 20 : static_cast<size_t>(GetDeviceProp().l2CacheSize) / 4 * 3;
        }();
        // Ranges from 1 MiB: the projections and the hyper-connection, router and shared-expert weights whose
        // kernels follow the wait. Smaller ranges add nothing measurable.
        static const size_t min_bytes =
            static_cast<size_t>(ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_L2_PREFETCH_MIN_KB", 1024))
            << 10;
        auto& registry = decode_l2_prefetch::Registry::Instance();
        std::vector<decode_l2_prefetch::Range> ranges;
        if (registry.RangesAfter(GetSessionKey(), this, min_bytes, budget, ranges) &&
            (lane = registry.LaneFor(GetSessionKey(), Stream(context))) != nullptr) {
          for (const auto& r : ranges) {
            if (l2.ranges.count == kMoEPackedL2PrefetchMaxRanges) break;
            l2.ranges.ptr[l2.ranges.count] = static_cast<const char*>(r.ptr);
            l2.ranges.bytes[l2.ranges.count++] = r.bytes;
          }
          l2.side = lane->side;
          l2.fork = lane->fork;
          l2.join = lane->join;
        }
      }
      cudaStream_t decode_stream = Stream(context);
      const bool use_l2 = lane != nullptr && l2.ranges.count > 0;
      const int n_peers = st.HasPeerDecodeActive() ? static_cast<int>(st.peer_devices.size()) : 0;
      const bool use_peer_decode =
          n_peers > 0 && st.d_peer_expert_to_slot != nullptr &&
          st.d_peer_decode_pinned_primary != nullptr && st.session_controller != nullptr;
      if (use_peer_decode) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamIsCapturing(decode_stream, &cap_status)));
        if (cap_status == cudaStreamCaptureStatusActive) {
          st.session_controller->RecordCapturedPeerDecodeNode(
              const_cast<MoEPacked<T>*>(this), static_cast<int>(num_rows));
        } else if (cap_status == cudaStreamCaptureStatusNone) {
          ORT_RETURN_IF_ERROR(st.session_controller->LaunchEagerPeerDecodeNode(
              const_cast<MoEPacked<T>*>(this), static_cast<int>(num_rows)));
        }
      }
      // The GatedAdd that consumes this output can run the shared expert before the CPU wait and finalize. Only
      // outputs GetCapability proved to have exactly that consumer are deferred.
      static const bool allow_shared_expert_overlap = []() noexcept -> bool {
        const std::string raw = GetEnvironmentVar("ORT_MOE_PACKED_OVERLAP_SHARED_EXPERT");
        return raw.empty() || raw != "0";
      }();
      onnxruntime::cuda::MoeSharedExpertBridge* bridge =
          st.session_controller ? &st.session_controller->SharedExpertBridge() : nullptr;
      if (bridge != nullptr && bridge->HasPending()) {
        ORT_RETURN_IF(bridge->FlushStream(decode_stream) != 0,
                      "MoEPacked failed to flush pending shared-expert bridge entry.");
      }
      const bool defer_to_shared_expert =
          is_bf16 && allow_shared_expert_overlap && !use_l2 && bridge != nullptr &&
          !output0_name_.empty() && bridge->IsEligibleRoutedOutput(output0_name_);
      if (defer_to_shared_expert) {
        st.deferred_num_rows = static_cast<int>(num_rows);
        st.deferred_num_peers = use_peer_decode ? n_peers : 0;
        st.deferred_output = output->MutableDataRaw();
      }
      ORT_RETURN_IF_ERROR(LaunchMoEPackedOffloadDecodeCuda(
          decode_stream,
          is_bf16,
          input->DataRaw(),
          router_probs->DataRaw(),
          owner.gpu_gate_bank,
          owner.gpu_up_bank,
          owner.gpu_down_bank,
          owner.d_expert_to_slot.get(),
          owner.d_borrowed_weights ? owner.num_experts : owner.max_physical_slots,
          p,
          st.tail_sub_threshold,
          st.tail_sub_min_rank,
          min_expert_weight,
          st.skip_tail_cold_only,
          st.d_decode_ws.get(),
          st.d_decode_pinned,
          output->MutableDataRaw(),
          owner.d_uva_gate_ptrs,
          owner.d_uva_up_ptrs,
          owner.d_uva_down_ptrs,
          owner.uva_share_256,
          static_cast<int>(num_rows),
          d_active_rows,
          use_l2 ? &l2 : nullptr,
          use_peer_decode ? st.d_peer_expert_to_slot.get() : nullptr,
          use_peer_decode ? n_peers : 0,
          use_peer_decode ? st.d_peer_decode_pinned_primary : nullptr,
          defer_to_shared_expert));
      if (use_peer_decode) {
        st.peer_decode_launches.fetch_add(1, std::memory_order_relaxed);
      }
      if (defer_to_shared_expert) {
        ORT_RETURN_IF(bridge->Defer(decode_stream, output->MutableDataRaw(),
                                    &MoEPacked<T>::LaunchDeferredFinalizeStatic,
                                    const_cast<MoEPacked<T>*>(this)) != 0,
                      "MoEPacked failed to flush prior pending shared-expert bridge entry.");
      }
      if (use_l2) {
        decode_l2_prefetch::Registry::Instance().MarkPending(*lane, decode_stream);
      }
      return Status::OK();
    }

    // 2. Prefill path: resident Tensor-Core launch + double-buffered wave streaming of cold experts.
    // Single 8192-row chunks stream each cold expert once per 8K prefill. Resolved working and pinned budgets shrink
    // the chunk and wave sizes; session.moe.offload.prefill_wave_experts caps the experts per wave.
    const auto& policy = offload_policy_;
    const bool needs_streaming = occ_slots < st.num_experts;
    int wave_experts = std::clamp<int>(policy.prefill_wave_experts, 1, MoEPackedSharedPrefillWaveStaging::kWaveExperts);
    if (!owner.evictable_host_experts.empty() && owner.host_cache_slots > 0) {
      wave_experts = std::min(wave_experts, static_cast<int>(owner.host_cache_slots));
    }
    int64_t max_chunk = std::min<int64_t>(num_rows, kMoEPackedMaxOffloadChunkRows);
    auto sess_pinned = st.session_controller ? st.session_controller->PinnedBudget() : nullptr;

    MoEPackedParams max_params{};
    fill_common_params(max_params);
    const bool in_warmup = st.InWarmup();
    const bool owner_peer_prefill = !owner.peer_devices.empty() && owner.peer_resident_slots > 0;
    // Peer co-execution needs the host-sorted routes of the synchronous path.
    const bool can_async_wave_prefill =
        needs_streaming &&
        !owner_peer_prefill &&
        !in_warmup &&
        min_expert_weight <= 0.0f &&
        wave_experts <= 32 &&
        owner.is_evictable_host_expert.empty() &&
        (owner.d_borrowed_weights == nullptr || owner.active_physical_slots >= owner.resident_slots) &&
        (num_rows * k_) >= 2048;

    auto& wave_staging = MoEPackedSharedPrefillWaveStaging::ForDevice(GetDeviceId());
    std::lock_guard<std::mutex> wave_lk(wave_staging.mu);
    if (!can_async_wave_prefill) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
    }
    if ((!needs_streaming && (wave_staging.bank_bytes > 0 || wave_staging.device_route_cap > 0)) ||
        (wave_staging.bank_bytes > 0 && wave_staging.bank_session_pinned_budget != sess_pinned)) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
      ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
      wave_staging.FreeBanks();
      if (!needs_streaming) {
        wave_staging.FreeWaveDeviceRouteBuffers();
      }
    }
    if (wave_staging.pinned_route_cap > 0 && wave_staging.route_session_pinned_budget != sess_pinned) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
      ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
      wave_staging.FreePinnedRouteBuffers();
    }

    auto compute_avail_pinned = [&]() -> size_t {
      size_t limit = static_cast<size_t>(policy.pinned_bytes);
      if (sess_pinned) {
        const auto stats = sess_pinned->GetStats();
        const size_t wave_held = wave_staging.AccountedBytesFor(sess_pinned);
        const size_t other_used = (stats.committed + stats.pending > wave_held)
                                      ? (stats.committed + stats.pending - wave_held)
                                      : 0;
        const size_t sess_rem = (stats.limit > other_used) ? (stats.limit - other_used) : 0;
        limit = std::min(limit, sess_rem);
      }
      if (auto host_ledger = GetCudaHostPinnedMemoryBudget()) {
        const auto hstats = host_ledger->GetStats();
        if (hstats.limit < std::numeric_limits<size_t>::max()) {
          const size_t wave_held =
              wave_staging.bank_accounted_pinned_bytes + wave_staging.route_accounted_pinned_bytes;
          const size_t other_used = (hstats.committed + hstats.pending > wave_held)
                                        ? (hstats.committed + hstats.pending - wave_held)
                                        : 0;
          const size_t host_rem = (hstats.limit > other_used) ? (hstats.limit - other_used) : 0;
          limit = std::min(limit, host_rem);
        }
      }
      return limit;
    };
    size_t avail_pinned = compute_avail_pinned();
    const size_t wave_slot_cap = st.MaxSlotBytes();
    if (needs_streaming) {
      const size_t per_wave_expert = 2 * wave_slot_cap;
      const size_t min_route_bytes =
          MoEPackedSharedPrefillWaveStaging::RoutePinnedBytes(static_cast<size_t>(k_));
      if (avail_pinned < min_route_bytes + per_wave_expert && st.session_controller) {
        MoEPackedDoorbellService::Instance().ReclaimSessionDecodePinned(
            st.session_controller.get(), Stream(context));
        avail_pinned = compute_avail_pinned();
      }
      while (max_chunk > 1) {
        const size_t route_bytes =
            MoEPackedSharedPrefillWaveStaging::RoutePinnedBytes(static_cast<size_t>(max_chunk * k_));
        if (avail_pinned >= route_bytes + per_wave_expert) break;
        max_chunk = (max_chunk + 1) / 2;
      }
      const size_t route_bytes =
          MoEPackedSharedPrefillWaveStaging::RoutePinnedBytes(static_cast<size_t>(max_chunk * k_));
      const size_t fit = avail_pinned > route_bytes ? (avail_pinned - route_bytes) / per_wave_expert : 0;
      ORT_RETURN_IF(fit == 0, "MoEPacked prefill streaming needs ", route_bytes + per_wave_expert,
                    " pinned bytes (two single-expert staging banks and routing buffers), which exceeds "
                    "session.moe.offload.pinned_bytes (",
                    static_cast<size_t>(policy.pinned_bytes), ").");
      wave_experts = static_cast<int>(std::min<size_t>(static_cast<size_t>(wave_experts), fit));
    }

    size_t ws_bytes = 0;
    for (;;) {
      max_params.num_rows = static_cast<int>(max_chunk);
      ORT_RETURN_IF_ERROR(
          GetMoEPackedWorkspaceBytes(max_params, sizeof(T), MoEPackedWorkspaceMode::GroupTiles, ws_bytes));
      const size_t chunk_routes = static_cast<size_t>(max_chunk * k_);
      const size_t gpu_bank_bytes = needs_streaming ? 2 * static_cast<size_t>(wave_experts) * wave_slot_cap : 0;
      const size_t wave_meta_gpu_bytes =
          needs_streaming ? MoEPackedSharedPrefillWaveStaging::WaveRouteDeviceBytes(chunk_routes) : 0;
      const size_t total_working_bytes = ws_bytes + gpu_bank_bytes + wave_meta_gpu_bytes;
      if (policy.device_working_bytes == 0 || total_working_bytes <= policy.device_working_bytes) {
        break;
      }
      if (needs_streaming && wave_experts > 1 &&
          (max_chunk == 1 || gpu_bank_bytes > policy.device_working_bytes / 2)) {
        wave_experts = (wave_experts + 1) / 2;
        continue;
      }
      if (max_chunk > 1) {
        max_chunk = (max_chunk + 1) / 2;
        continue;
      }
      ORT_RETURN_IF(true, "MoEPacked prefill working set (", total_working_bytes,
                    " bytes: one-row scratch and GPU staging banks) exceeds session.moe.offload.device_working_bytes (",
                    policy.device_working_bytes, ").");
    }
    const size_t req_bank_bytes = needs_streaming ? static_cast<size_t>(wave_experts) * wave_slot_cap : 0;
    const size_t chunk_route_cap = static_cast<size_t>(max_chunk * k_);
    const size_t req_route_pinned = MoEPackedSharedPrefillWaveStaging::RoutePinnedBytes(chunk_route_cap);
    const size_t kept_route_pinned =
        MoEPackedSharedPrefillWaveStaging::RoutePinnedBytes(std::max(chunk_route_cap, wave_staging.pinned_route_cap));
    const size_t kept_bank_bytes = std::max(req_bank_bytes, wave_staging.bank_bytes);
    const size_t kept_wave_meta_gpu =
        needs_streaming
            ? MoEPackedSharedPrefillWaveStaging::WaveRouteDeviceBytes(
                  std::max(chunk_route_cap, wave_staging.device_route_cap))
            : 0;
    if (needs_streaming && wave_staging.bank_bytes > req_bank_bytes &&
        ((policy.device_working_bytes > 0 &&
          ws_bytes + 2 * kept_bank_bytes + kept_wave_meta_gpu > policy.device_working_bytes) ||
         (kept_route_pinned + 2 * kept_bank_bytes > avail_pinned))) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
      ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
      wave_staging.FreeBanks();
    }
    if (wave_staging.pinned_route_cap > chunk_route_cap &&
        kept_route_pinned + 2 * std::max(req_bank_bytes, wave_staging.bank_bytes) > avail_pinned) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
      ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
      wave_staging.FreePinnedRouteBuffers();
    }
    if (needs_streaming && wave_staging.device_route_cap > chunk_route_cap &&
        policy.device_working_bytes > 0 &&
        ws_bytes + 2 * std::max(req_bank_bytes, wave_staging.bank_bytes) + kept_wave_meta_gpu >
            policy.device_working_bytes) {
      ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
      ORT_RETURN_IF_ERROR(wave_staging.WaitForBanks());
      wave_staging.FreeWaveDeviceRouteBuffers();
    }
    auto workspace = GetScratchBuffer<uint8_t>(ws_bytes, GetComputeStream(context));
    if (!needs_streaming && avail_pinned < req_route_pinned && st.session_controller) {
      MoEPackedDoorbellService::Instance().ReclaimSessionDecodePinned(
          st.session_controller.get(), Stream(context));
      avail_pinned = compute_avail_pinned();
    }
    const bool use_pinned_routes = needs_streaming || (avail_pinned >= req_route_pinned);
    std::vector<int32_t> pageable_topk_idx;
    std::vector<float> pageable_topk_scales;
    std::vector<int32_t> pageable_res_sorted_routes;
    std::vector<MoEPackedTile> pageable_res_tiles;
    int32_t pageable_res_num_tiles = 0;
    if (use_pinned_routes) {
      ORT_RETURN_IF_ERROR(wave_staging.EnsureRouteCapacity(chunk_route_cap, needs_streaming, sess_pinned));
    } else {
      ORT_RETURN_IF_ERROR(wave_staging.EnsureRouteCapacity(0, false, nullptr));
      pageable_topk_idx.resize(chunk_route_cap);
      pageable_topk_scales.resize(chunk_route_cap);
      pageable_res_sorted_routes.resize(chunk_route_cap);
      pageable_res_tiles.resize(MoEPackedSharedPrefillWaveStaging::MaxTilesForRoutes(chunk_route_cap));
    }
    int32_t* h_topk_idx = use_pinned_routes ? wave_staging.pinned_topk_idx : pageable_topk_idx.data();
    float* h_topk_scales = use_pinned_routes ? wave_staging.pinned_topk_scales : pageable_topk_scales.data();
    int32_t* h_res_sorted_routes =
        use_pinned_routes ? wave_staging.pinned_res_sorted_routes : pageable_res_sorted_routes.data();
    MoEPackedTile* h_res_tiles = use_pinned_routes ? wave_staging.pinned_res_tiles : pageable_res_tiles.data();
    int32_t* h_res_num_tiles = use_pinned_routes ? wave_staging.pinned_res_num_tiles : &pageable_res_num_tiles;
    cudaStream_t stream = Stream(context);
    if (can_async_wave_prefill && wave_staging.last_use_pending) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(stream, wave_staging.last_use_done, 0)));
    }
    bool prefill_completed_ok = false;
    // Drain both streams on any failure before local pageable buffers or shared staging locks unwind.
    auto cleanup_prefill_on_error = gsl::finally([&wave_staging, stream, &prefill_completed_ok]() {
      if (!prefill_completed_ok) {
        wave_staging.DrainStreamsOnError(stream);
      }
    });

    const uint8_t* in_bytes = static_cast<const uint8_t*>(input->DataRaw());
    const uint8_t* rp_bytes = static_cast<const uint8_t*>(router_probs->DataRaw());
    uint8_t* out_bytes = static_cast<uint8_t*>(output->MutableDataRaw());

    for (int64_t r0 = 0; r0 < num_rows; r0 += max_chunk) {
      const int chunk_rows = static_cast<int>(std::min<int64_t>(max_chunk, num_rows - r0));
      const int total_routes = chunk_rows * static_cast<int>(k_);
      const bool use_prefill_tiles = ((is_bf16 && bf16_tc_supported_) || is_exl3) && (total_routes >= 2048);
      const int tile_cap = use_prefill_tiles ? 64 : 8;
      // Same bound as GetMoEPackedWorkspaceBytes; every tile holds at least one route.
      const int max_tiles_alloc =
          (total_routes <= 128) ? total_routes : ((total_routes + 7) / 8 + static_cast<int>(num_experts));

      MoEPackedParams chunk_params = max_params;
      chunk_params.num_rows = chunk_rows;

      uint8_t* ws_ptr = workspace.get();
      float* d_topk_scales = reinterpret_cast<float*>(ws_ptr);
      ws_ptr += AlignUp256(static_cast<size_t>(total_routes) * sizeof(float));
      int* d_topk_indices = reinterpret_cast<int*>(ws_ptr);
      ws_ptr += AlignUp256(static_cast<size_t>(total_routes) * sizeof(int));
      int* d_sorted_routes = reinterpret_cast<int*>(ws_ptr);
      ws_ptr += AlignUp256(static_cast<size_t>(total_routes) * sizeof(int));
      MoEPackedTile* d_tiles = reinterpret_cast<MoEPackedTile*>(ws_ptr);
      ws_ptr += AlignUp256(static_cast<size_t>(max_tiles_alloc) * sizeof(MoEPackedTile));
      int* d_num_tiles = reinterpret_cast<int*>(ws_ptr);
      ws_ptr += AlignUp256(sizeof(int));
      void* d_fc1_out = ws_ptr;
      ws_ptr += AlignUp256(static_cast<size_t>(total_routes) * inter_size * sizeof(T));
      void* d_fc2_out = ws_ptr;

      const void* chunk_in = in_bytes + static_cast<size_t>(r0 * hidden_size) * sizeof(T);
      const void* chunk_rp = rp_bytes + static_cast<size_t>(r0 * num_experts) * router_probs->DataType()->Size();
      void* chunk_out = out_bytes + static_cast<size_t>(r0 * hidden_size) * sizeof(T);

      // 2a. Router (sigmoid+bias or softmax) + TopK on GPU and copy indices/scales (+ chunk_in when hybrid CPU/GPU
      // prefill is active) to host staging.
      static const bool enable_prefill_cpu_split = []() {
        const std::string v = GetEnvironmentVar("ORT_MOE_PACKED_PREFILL_CPU_SHARE");
        return v.empty() || v != "0";
      }();
      auto& cpu_split_runner = MoEPackedPrefillCpuSplitRunner::ForDevice(st.device_id);
      const bool can_cpu_split =
          enable_prefill_cpu_split && !in_warmup && chunk_rows >= 128 && owner.HasHostVmm() &&
          !st.situ_activation && !st.relu_squared && st.host_gate_up_scales.empty() && st.host_down_scales.empty() &&
          st.cpu_execution_enabled && st.CpuQ8DotRequested() && st.cpu_threads >= 4 && is_bf16 &&
          (hidden_size % 32) == 0 && hidden_size <= kMoEPackedMaxHiddenSize &&
          (inter_size % 32) == 0 && inter_size <= MoEPackedPrefillCpuSplitRunner::kMaxInterQ8Blocks * 32 &&
          !gguf_quant::IsUnquantizedGgmlType(st.gate_type) &&
          !gguf_quant::IsUnquantizedGgmlType(st.up_type) &&
          !gguf_quant::IsUnquantizedGgmlType(st.down_type) &&
          gguf_quant::SupportsGgufQ8VecDotCpu(st.gate_type) &&
          gguf_quant::SupportsGgufQ8VecDotCpu(st.up_type) &&
          gguf_quant::SupportsGgufQ8VecDotCpu(st.down_type) &&
          cpu_split_runner.EnsureHostBuffers(st.device_id, chunk_rows, static_cast<int>(hidden_size));
      ORT_RETURN_IF_ERROR(LaunchMoEPackedRoutingCuda(
          stream, is_bf16, chunk_rp, chunk_params, d_topk_scales, d_topk_indices));
#if defined(_WIN32)
      static const int lookahead_min_rows =
          ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_WIN_PREFILL_LOOKAHEAD_MIN_ROWS", 1024);
      if (r0 == 0 && lookahead_min_rows > 0 && chunk_rows >= lookahead_min_rows &&
          st.IsDirectFileMapped() && !st.InWarmup()) {
        const void* scope = st.session_controller.get();
        std::lock_guard<std::mutex> pf_lk(g_moepacked_mapped_layers_mu);
        g_moepacked_mapped_layers[{scope, st.layer_index}] = &st;
        const auto next_it = g_moepacked_mapped_layers.find({scope, st.layer_index + 1});
        if (next_it != g_moepacked_mapped_layers.end()) {
          next_it->second->PostMappedNonResidentPrefetch();
        }
      }
#endif

      const bool use_async_chunk =
          can_async_wave_prefill &&
          wave_staging.pinned_exp_counts != nullptr &&
          wave_staging.d_exp_counts != nullptr &&
          total_routes >= 2048;
      if (use_async_chunk) {
        int active_slots = 0;
        std::array<int32_t, MoEPackedSharedPrefillWaveStaging::kMaxExperts> slot_snap{};
        {
          std::lock_guard<std::mutex> state_lk(owner.state_mu);
          active_slots = owner.d_borrowed_weights
                             ? static_cast<int>(owner.slot_to_expert.size())
                             : static_cast<int>(owner.active_physical_slots);
          for (int e = 0; e < num_experts; ++e) {
            slot_snap[static_cast<size_t>(e)] = owner.host_expert_to_slot[static_cast<size_t>(e)];
          }
        }

        ORT_RETURN_IF_ERROR(LaunchMoEPackedBuildResidentTilesCuda(
            stream, tile_cap, d_topk_indices, owner.d_expert_to_slot.get(), active_slots,
            total_routes, static_cast<int>(num_experts), d_sorted_routes, d_tiles, d_num_tiles,
            wave_staging.d_exp_counts));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            wave_staging.pinned_exp_counts, wave_staging.d_exp_counts,
            static_cast<size_t>(num_experts) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(wave_staging.exp_counts_ready, stream)));

        // Launch resident-expert Tensor-Core tiles immediately so the tiny 512-byte D2H copy and CPU wave planning
        // execute underneath GPU resident GEMMs with zero stream bubble.
        if (active_slots > 0) {
          const int max_res_tiles =
              std::min(total_routes, (total_routes + tile_cap - 1) / tile_cap + active_slots);
          MoEPackedParams res_params = chunk_params;
          owner.SetResidentParams(res_params);
          res_params.gate_up_scales = owner.d_res_gate_up_scales.get();
          res_params.down_scales = owner.d_res_down_scales.get();
          ORT_RETURN_IF_ERROR(LaunchMoEPackedGroupTilesCuda(
              stream, is_bf16, use_prefill_tiles, chunk_in,
              owner.gpu_gate_bank, owner.gpu_up_bank, owner.gpu_down_bank,
              d_sorted_routes, d_tiles, d_num_tiles, max_res_tiles, res_params, d_fc1_out, d_fc2_out));
        }

        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(wave_staging.exp_counts_ready)));
        const int32_t* h_exp_counts = wave_staging.pinned_exp_counts;

        int64_t exact_hit_routes = 0;
        int64_t exact_cold_routes = 0;
        std::vector<int> cold_experts;
        cold_experts.reserve(static_cast<size_t>(num_experts));
        const float prefill_ema_scale = std::min(1.0f, 8.0f / static_cast<float>(std::max(1, chunk_rows)));
        {
          std::lock_guard<std::mutex> state_lk(owner.state_mu);
          for (int e = 0; e < num_experts; ++e) {
            const int32_t cnt = h_exp_counts[e];
            owner.expert_ema[static_cast<size_t>(e)] =
                0.85f * owner.expert_ema[static_cast<size_t>(e)] +
                prefill_ema_scale * static_cast<float>(cnt);
            if (cnt <= 0) continue;
            const int32_t slot = slot_snap[static_cast<size_t>(e)];
            if (slot >= 0 && slot < active_slots) {
              exact_hit_routes += cnt;
            } else {
              exact_cold_routes += cnt;
              cold_experts.push_back(e);
            }
          }
          std::sort(cold_experts.begin(), cold_experts.end(), [&](int a, int b) {
            if (h_exp_counts[a] != h_exp_counts[b]) return h_exp_counts[a] > h_exp_counts[b];
            return owner.expert_ema[static_cast<size_t>(a)] > owner.expert_ema[static_cast<size_t>(b)];
          });
        }
        const int num_cold = static_cast<int>(cold_experts.size());
        const int wave0_cap = (num_cold > 8 && wave_experts >= 16) ? 8 : wave_experts;
        if (num_cold > 1) {
          const size_t w0_end = std::min<size_t>(cold_experts.size(), static_cast<size_t>(wave0_cap));
          std::sort(cold_experts.begin(), cold_experts.begin() + static_cast<ptrdiff_t>(w0_end),
                    [&](int a, int b) { return owner.ColdGatePtr(a) < owner.ColdGatePtr(b); });
          if (cold_experts.size() > w0_end) {
            std::sort(cold_experts.begin() + static_cast<ptrdiff_t>(w0_end), cold_experts.end(),
                      [&](int a, int b) { return owner.ColdGatePtr(a) < owner.ColdGatePtr(b); });
          }
        }
        const int num_waves = (num_cold <= 0)
                                  ? 0
                                  : (num_cold <= wave0_cap
                                         ? 1
                                         : (1 + (num_cold - wave0_cap + wave_experts - 1) / wave_experts));
        auto wave_bounds_async = [&](int w_idx, int& e_begin, int& w_cnt) {
          if (w_idx == 0) {
            e_begin = 0;
            w_cnt = std::min(wave0_cap, num_cold);
          } else {
            e_begin = wave0_cap + (w_idx - 1) * wave_experts;
            w_cnt = std::min(wave_experts, num_cold - e_begin);
          }
        };
        if (num_waves > 0) {
          const size_t exact_bank = static_cast<size_t>(wave_experts) * wave_slot_cap;
          size_t alloc_bank = exact_bank;
          if (wave_staging.bank_bytes == 0) {
            const size_t q5k_est_bank =
                static_cast<size_t>(wave_experts) *
                ((static_cast<size_t>(hidden_size) * static_cast<size_t>(inter_size) * 3 * 22) / 32 + 4096);
            const size_t cur_route_pinned =
                MoEPackedSharedPrefillWaveStaging::RoutePinnedBytes(wave_staging.pinned_route_cap);
            const size_t max_pin_bank = (avail_pinned > cur_route_pinned) ? ((avail_pinned - cur_route_pinned) / 2) : exact_bank;
            const size_t wave_dev_meta =
                MoEPackedSharedPrefillWaveStaging::WaveRouteDeviceBytes(wave_staging.device_route_cap);
            const size_t max_dev_bank =
                (policy.device_working_bytes > ws_bytes + wave_dev_meta)
                    ? ((policy.device_working_bytes - ws_bytes - wave_dev_meta) / 2)
                    : (policy.device_working_bytes == 0 ? q5k_est_bank : exact_bank);
            alloc_bank = std::max(exact_bank, std::min(q5k_est_bank, std::min(max_pin_bank, max_dev_bank)));
          }
          Status bank_st = wave_staging.EnsureBankCapacity(alloc_bank, sess_pinned);
          if (!bank_st.IsOK() && alloc_bank > exact_bank) {
            static_cast<void>(cudaGetLastError());
            bank_st = wave_staging.EnsureBankCapacity(exact_bank, sess_pinned);
          }
          ORT_RETURN_IF_ERROR(bank_st);
        }
        st.prefill_routes.fetch_add(static_cast<uint64_t>(exact_hit_routes + exact_cold_routes), std::memory_order_relaxed);
        st.prefill_hit_routes.fetch_add(static_cast<uint64_t>(exact_hit_routes), std::memory_order_relaxed);
        st.stream_tiles.fetch_add(1, std::memory_order_relaxed);
        st.stream_experts.fetch_add(static_cast<uint64_t>(num_cold), std::memory_order_relaxed);
        st.stream_waves.fetch_add(static_cast<uint64_t>(num_waves), std::memory_order_relaxed);
        st.stream_routes.fetch_add(static_cast<uint64_t>(exact_cold_routes), std::memory_order_relaxed);

        auto stage_and_enqueue_wave_async = [&](int w_idx) -> Status {
          const int b = w_idx & 1;
          int e_begin = 0;
          int w_cnt = 0;
          wave_bounds_async(w_idx, e_begin, w_cnt);

          if (st.is_var_cptc) {
            if (wave_staging.bank_in_flight[b]) {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(wave_staging.h2d_done[b])));
            }
            std::array<size_t, MoEPackedSharedPrefillWaveStaging::kWaveExperts> g_off{}, u_off{}, d_off{};
            size_t total_g = 0, total_u = 0, total_d = 0;
            for (int ls = 0; ls < w_cnt; ++ls) {
              const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
              g_off[static_cast<size_t>(ls)] = total_g;
              u_off[static_cast<size_t>(ls)] = total_u;
              d_off[static_cast<size_t>(ls)] = total_d;
              total_g += st.ExpertGateBytes(exp);
              total_u += st.ExpertUpBytes(exp);
              total_d += st.ExpertDownBytes(exp);
            }
            uint8_t* p_gate = wave_staging.pinned_bank[b];
            uint8_t* p_up = p_gate + total_g;
            uint8_t* p_down = p_up + total_u;
            uint8_t* g_dst = wave_staging.gpu_bank[b];
            uint8_t* u_dst = g_dst + total_g;
            uint8_t* d_dst = u_dst + total_u;
            auto* h_meta = wave_staging.pinned_wave_var_meta[b];
            std::vector<int> staged;
            staged.reserve(static_cast<size_t>(w_cnt));
            for (int ls = 0; ls < w_cnt; ++ls) {
              const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
              h_meta->gate_ptrs[ls] = g_dst + g_off[static_cast<size_t>(ls)];
              h_meta->up_ptrs[ls] = st.relu_squared ? h_meta->gate_ptrs[ls] : u_dst + u_off[static_cast<size_t>(ls)];
              h_meta->down_ptrs[ls] = d_dst + d_off[static_cast<size_t>(ls)];
              h_meta->gate_bits[ls] = st.var_expert_gate_bits[static_cast<size_t>(exp)];
              h_meta->down_bits[ls] = st.var_expert_down_bits[static_cast<size_t>(exp)];
              if (!owner.IsColdPinned(exp)) staged.push_back(ls);
            }
            if (!staged.empty()) {
              MoEPackedParallelPool::Instance().ParallelFor(
                  st.cpu_threads, static_cast<int>(staged.size()) * 3, [&](int task_idx) {
                    const int ls = staged[static_cast<size_t>(task_idx / 3)];
                    const int bank_id = task_idx % 3;
                    const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
                    if (bank_id == 0) {
                      std::memcpy(p_gate + g_off[static_cast<size_t>(ls)], owner.ColdGatePtr(exp),
                                  st.ExpertGateBytes(exp));
                    } else if (bank_id == 1) {
                      std::memcpy(p_up + u_off[static_cast<size_t>(ls)], owner.ColdUpPtr(exp),
                                  st.ExpertUpBytes(exp));
                    } else {
                      std::memcpy(p_down + d_off[static_cast<size_t>(ls)], owner.ColdDownPtr(exp),
                                  st.ExpertDownBytes(exp));
                    }
                  });
              st.stream_staged_experts.fetch_add(static_cast<uint64_t>(staged.size()), std::memory_order_relaxed);
            }
            if (!st.host_gate_up_scales.empty()) {
              for (int ls = 0; ls < w_cnt; ++ls) {
                wave_staging.pinned_wave_gu_scales[b][ls] =
                    st.host_gate_up_scales[static_cast<size_t>(cold_experts[static_cast<size_t>(e_begin + ls)])];
              }
            }
            if (!st.host_down_scales.empty()) {
              for (int ls = 0; ls < w_cnt; ++ls) {
                wave_staging.pinned_wave_dn_scales[b][ls] =
                    st.host_down_scales[static_cast<size_t>(cold_experts[static_cast<size_t>(e_begin + ls)])];
              }
            }
            if (wave_staging.bank_in_flight[b]) {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(wave_staging.copy_stream, wave_staging.compute_done[b], 0)));
            }
            if (staged.size() == static_cast<size_t>(w_cnt)) {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  wave_staging.gpu_bank[b], wave_staging.pinned_bank[b],
                  total_g + total_u + total_d, cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            } else {
              for (int ls = 0; ls < w_cnt; ++ls) {
                const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
                const bool pinned = owner.IsColdPinned(exp);
                const uint8_t* sg = pinned ? owner.ColdGatePtr(exp) : (p_gate + g_off[static_cast<size_t>(ls)]);
                const uint8_t* su = pinned ? owner.ColdUpPtr(exp) : (p_up + u_off[static_cast<size_t>(ls)]);
                const uint8_t* sd = pinned ? owner.ColdDownPtr(exp) : (p_down + d_off[static_cast<size_t>(ls)]);
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    g_dst + g_off[static_cast<size_t>(ls)], sg, st.ExpertGateBytes(exp),
                    cudaMemcpyHostToDevice, wave_staging.copy_stream)));
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    u_dst + u_off[static_cast<size_t>(ls)], su, st.ExpertUpBytes(exp),
                    cudaMemcpyHostToDevice, wave_staging.copy_stream)));
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    d_dst + d_off[static_cast<size_t>(ls)], sd, st.ExpertDownBytes(exp),
                    cudaMemcpyHostToDevice, wave_staging.copy_stream)));
              }
            }
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                wave_staging.d_wave_var_meta[b], h_meta, sizeof(MoEPackedSharedPrefillWaveStaging::WaveVarMeta),
                cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            if (!st.host_gate_up_scales.empty()) {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  wave_staging.d_wave_gu_scales[b], wave_staging.pinned_wave_gu_scales[b],
                  static_cast<size_t>(w_cnt) * sizeof(float), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            }
            if (!st.host_down_scales.empty()) {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  wave_staging.d_wave_dn_scales[b], wave_staging.pinned_wave_dn_scales[b],
                  static_cast<size_t>(w_cnt) * sizeof(float), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            }
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(wave_staging.h2d_done[b], wave_staging.copy_stream)));
            wave_staging.bank_in_flight[b] = true;
            return Status::OK();
          }

          const size_t w_gate_bytes = static_cast<size_t>(w_cnt) * st.gate_exp_bytes;
          const size_t w_up_bytes = static_cast<size_t>(w_cnt) * st.up_exp_bytes;
          const size_t w_down_bytes = static_cast<size_t>(w_cnt) * st.down_exp_bytes;

          std::vector<int> staged;
          staged.reserve(static_cast<size_t>(w_cnt));
          for (int local_s = 0; local_s < w_cnt; ++local_s) {
            if (!owner.IsColdPinned(cold_experts[static_cast<size_t>(e_begin + local_s)])) {
              staged.push_back(local_s);
            }
          }

          if (wave_staging.bank_in_flight[b]) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(wave_staging.h2d_done[b])));
          }
          uint8_t* p_gate = wave_staging.pinned_bank[b];
          uint8_t* p_up = p_gate + w_gate_bytes;
          uint8_t* p_down = p_up + w_up_bytes;

          if (!staged.empty()) {
            const int num_tasks = static_cast<int>(staged.size()) * 3;
            MoEPackedParallelPool::Instance().ParallelFor(st.cpu_threads, num_tasks, [&](int task_idx) {
              const int local_s = staged[static_cast<size_t>(task_idx / 3)];
              const int bank_id = task_idx % 3;
              const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
              if (bank_id == 0) {
                std::memcpy(p_gate + static_cast<size_t>(local_s) * st.gate_exp_bytes,
                            owner.ColdGatePtr(exp), st.gate_exp_bytes);
              } else if (bank_id == 1) {
                std::memcpy(p_up + static_cast<size_t>(local_s) * st.up_exp_bytes,
                            owner.ColdUpPtr(exp), st.up_exp_bytes);
              } else {
                std::memcpy(p_down + static_cast<size_t>(local_s) * st.down_exp_bytes,
                            owner.ColdDownPtr(exp), st.down_exp_bytes);
              }
            });
            st.stream_staged_experts.fetch_add(static_cast<uint64_t>(staged.size()), std::memory_order_relaxed);
          }
          if (!st.host_gate_up_scales.empty()) {
            for (int local_s = 0; local_s < w_cnt; ++local_s) {
              const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
              wave_staging.pinned_wave_gu_scales[b][local_s] = st.host_gate_up_scales[static_cast<size_t>(exp)];
            }
          }
          if (!st.host_down_scales.empty()) {
            for (int local_s = 0; local_s < w_cnt; ++local_s) {
              const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
              wave_staging.pinned_wave_dn_scales[b][local_s] = st.host_down_scales[static_cast<size_t>(exp)];
            }
          }

          if (wave_staging.bank_in_flight[b]) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(wave_staging.copy_stream, wave_staging.compute_done[b], 0)));
          }
          if (staged.size() == static_cast<size_t>(w_cnt)) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                wave_staging.gpu_bank[b], wave_staging.pinned_bank[b],
                w_gate_bytes + w_up_bytes + w_down_bytes,
                cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          } else {
            uint8_t* g_dst = wave_staging.gpu_bank[b];
            uint8_t* u_dst = g_dst + w_gate_bytes;
            uint8_t* d_dst = u_dst + w_up_bytes;
            const auto sources = [&](int local_s) -> std::array<const uint8_t*, 3> {
              const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
              if (owner.IsColdPinned(exp)) return {owner.ColdGatePtr(exp), owner.ColdUpPtr(exp), owner.ColdDownPtr(exp)};
              const size_t s = static_cast<size_t>(local_s);
              return {p_gate + s * st.gate_exp_bytes, p_up + s * st.up_exp_bytes, p_down + s * st.down_exp_bytes};
            };
            for (int local_s = 0; local_s < w_cnt;) {
              const auto src0 = sources(local_s);
              int run_len = 1;
              while (local_s + run_len < w_cnt) {
                const auto next = sources(local_s + run_len);
                if (next[0] != src0[0] + static_cast<size_t>(run_len) * st.gate_exp_bytes ||
                    next[1] != src0[1] + static_cast<size_t>(run_len) * st.up_exp_bytes ||
                    next[2] != src0[2] + static_cast<size_t>(run_len) * st.down_exp_bytes) {
                  break;
                }
                ++run_len;
              }
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  g_dst + static_cast<size_t>(local_s) * st.gate_exp_bytes,
                  src0[0],
                  static_cast<size_t>(run_len) * st.gate_exp_bytes,
                  cudaMemcpyHostToDevice, wave_staging.copy_stream)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  u_dst + static_cast<size_t>(local_s) * st.up_exp_bytes,
                  src0[1],
                  static_cast<size_t>(run_len) * st.up_exp_bytes,
                  cudaMemcpyHostToDevice, wave_staging.copy_stream)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  d_dst + static_cast<size_t>(local_s) * st.down_exp_bytes,
                  src0[2],
                  static_cast<size_t>(run_len) * st.down_exp_bytes,
                  cudaMemcpyHostToDevice, wave_staging.copy_stream)));
              local_s += run_len;
            }
          }
          if (!st.host_gate_up_scales.empty()) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                wave_staging.d_wave_gu_scales[b], wave_staging.pinned_wave_gu_scales[b],
                static_cast<size_t>(w_cnt) * sizeof(float),
                cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          }
          if (!st.host_down_scales.empty()) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                wave_staging.d_wave_dn_scales[b], wave_staging.pinned_wave_dn_scales[b],
                static_cast<size_t>(w_cnt) * sizeof(float),
                cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(wave_staging.h2d_done[b], wave_staging.copy_stream)));
          wave_staging.bank_in_flight[b] = true;
          return Status::OK();
        };

        if (num_waves > 0) {
          ORT_RETURN_IF_ERROR(stage_and_enqueue_wave_async(0));
        }
        for (int w_idx = 0; w_idx < num_waves; ++w_idx) {
          const int b = w_idx & 1;
          int e_begin = 0;
          int w_cnt = 0;
          wave_bounds_async(w_idx, e_begin, w_cnt);
          const size_t w_gate_bytes = static_cast<size_t>(w_cnt) * st.gate_exp_bytes;
          const size_t w_up_bytes = static_cast<size_t>(w_cnt) * st.up_exp_bytes;

          int w_route_cnt = 0;
          MoEPackedWaveExperts wave_exp_ids{};
          for (int local_s = 0; local_s < w_cnt; ++local_s) {
            const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
            wave_exp_ids.ids[local_s] = exp;
            w_route_cnt += h_exp_counts[exp];
          }
          const int max_wave_tiles =
              std::min(total_routes, (w_route_cnt + tile_cap - 1) / tile_cap + w_cnt);

          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(stream, wave_staging.h2d_done[b], 0)));
          ORT_RETURN_IF_ERROR(LaunchMoEPackedBuildWaveTilesCuda(
              stream, tile_cap, d_topk_indices, wave_exp_ids, w_cnt,
              total_routes, static_cast<int>(num_experts),
              wave_staging.d_wave_sorted_routes[b], wave_staging.d_wave_tiles[b], wave_staging.d_wave_num_tiles[b]));

          const uint8_t* g_bank = wave_staging.gpu_bank[b];
          const uint8_t* u_bank = g_bank + w_gate_bytes;
          const uint8_t* d_bank = u_bank + w_up_bytes;
          MoEPackedParams wave_params = chunk_params;
          wave_params.gate_up_scales = st.host_gate_up_scales.empty() ? nullptr : wave_staging.d_wave_gu_scales[b];
          wave_params.down_scales = st.host_down_scales.empty() ? nullptr : wave_staging.d_wave_dn_scales[b];
          if (st.is_var_cptc) {
            wave_params.var_gate_ptrs = wave_staging.d_wave_var_meta[b]->gate_ptrs;
            wave_params.var_up_ptrs = wave_staging.d_wave_var_meta[b]->up_ptrs;
            wave_params.var_down_ptrs = wave_staging.d_wave_var_meta[b]->down_ptrs;
            wave_params.var_gate_bits = wave_staging.d_wave_var_meta[b]->gate_bits;
            wave_params.var_down_bits = wave_staging.d_wave_var_meta[b]->down_bits;
          }
          ORT_RETURN_IF_ERROR(LaunchMoEPackedGroupTilesCuda(
              stream, is_bf16, use_prefill_tiles, chunk_in,
              g_bank, u_bank, d_bank,
              wave_staging.d_wave_sorted_routes[b], wave_staging.d_wave_tiles[b], wave_staging.d_wave_num_tiles[b],
              max_wave_tiles, wave_params, d_fc1_out, d_fc2_out));

          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(wave_staging.compute_done[b], stream)));
          if (w_idx + 1 < num_waves) {
            ORT_RETURN_IF_ERROR(stage_and_enqueue_wave_async(w_idx + 1));
          }
        }

        ORT_RETURN_IF_ERROR(LaunchMoEPackedFinalizeOnlyCuda(
            stream, is_bf16, d_fc2_out, d_topk_scales, chunk_rows,
            static_cast<int>(hidden_size), static_cast<int>(k_), chunk_out));
        continue;
      }

      if (can_async_wave_prefill) {
        ORT_RETURN_IF_ERROR(wave_staging.WaitForPreviousUse());
      }
      const size_t chunk_act_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(hidden_size) * sizeof(T);
      const bool use_peer_prefill = owner_peer_prefill && chunk_rows >= 16;
      const size_t n_prefill_peers = use_peer_prefill ? owner.peer_devices.size() : 0;
      std::array<MoEPackedSharedPeerPrefillEngine*, kMaxMoEPackedPeerDevices> peer_engs{};
      std::array<std::unique_lock<std::mutex>, kMaxMoEPackedPeerDevices> peer_eng_lks{};
      if (use_peer_prefill) {
        size_t peer_ws_req = 0;
        ORT_RETURN_IF_ERROR(
            GetMoEPackedWorkspaceBytes(chunk_params, sizeof(T), MoEPackedWorkspaceMode::GroupTiles, peer_ws_req));
        for (size_t p = 0; p < n_prefill_peers; ++p) {
          const int p_dev_id = owner.peer_devices[p].device_id;
          peer_engs[p] = &MoEPackedSharedPeerPrefillEngine::ForDevices(GetDeviceId(), p_dev_id);
          peer_eng_lks[p] = std::unique_lock<std::mutex>(peer_engs[p]->api_mu);
          ORT_RETURN_IF_ERROR(peer_engs[p]->EnsureCapacity(
              GetDeviceId(), p_dev_id, chunk_act_bytes, static_cast<size_t>(total_routes), peer_ws_req));
        }
      }
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
          h_topk_idx, d_topk_indices, static_cast<size_t>(total_routes) * sizeof(int32_t),
          cudaMemcpyDeviceToHost, stream)));
      if (can_cpu_split) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            cpu_split_runner.HostInBf16(), chunk_in,
            static_cast<size_t>(chunk_rows) * static_cast<size_t>(hidden_size) * sizeof(uint16_t),
            cudaMemcpyDeviceToHost, stream)));
      }
      const bool host_scales = use_peer_prefill || min_expert_weight > 0.0f || (in_warmup && needs_streaming);
      if (host_scales) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            h_topk_scales, d_topk_scales, static_cast<size_t>(total_routes) * sizeof(float),
            cudaMemcpyDeviceToHost, stream)));
      }
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            peer_engs[p]->h_chunk_in, chunk_in, chunk_act_bytes, cudaMemcpyDeviceToHost, stream)));
      }
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamSynchronize(stream)));

      // 2b. Bucket routes by expert on CPU with zero heap churn (two-pass flat counting sort)
      std::array<int, 512> exp_counts{};
      std::array<int, 513> exp_offsets{};
      bool any_pruned = false;
      for (int r = 0; r < total_routes; ++r) {
        const int e = h_topk_idx[r];
        if (min_expert_weight > 0.0f && (r % static_cast<int>(k_)) > 0 &&
            h_topk_scales[r] < min_expert_weight) {
          h_topk_scales[r] = 0.0f;
          h_topk_idx[r] = -1;
          any_pruned = true;
          continue;
        }
        if (e >= 0 && e < num_experts) {
          ++exp_counts[static_cast<size_t>(e)];
        }
      }
      for (int e = 0; e < num_experts; ++e) {
        exp_offsets[static_cast<size_t>(e + 1)] = exp_offsets[static_cast<size_t>(e)] + exp_counts[static_cast<size_t>(e)];
      }
      std::vector<int> flat_routes(static_cast<size_t>(exp_offsets[static_cast<size_t>(num_experts)]));
      {
        std::array<int, 513> wr = exp_offsets;
        for (int r = 0; r < total_routes; ++r) {
          const int e = h_topk_idx[r];
          if (e >= 0 && e < num_experts) {
            flat_routes[static_cast<size_t>(wr[static_cast<size_t>(e)]++)] = r;
          }
        }
      }

      if (!in_warmup) {
        st.prefill_routes.fetch_add(static_cast<uint64_t>(total_routes), std::memory_order_relaxed);
        st.stream_tiles.fetch_add(1, std::memory_order_relaxed);
        const float prefill_ema_scale = std::min(1.0f, 8.0f / static_cast<float>(std::max(1, chunk_rows)));
        std::lock_guard<std::mutex> state_lk(owner.state_mu);
        for (int e = 0; e < num_experts; ++e) {
          owner.expert_ema[static_cast<size_t>(e)] =
              0.85f * owner.expert_ema[static_cast<size_t>(e)] +
              prefill_ema_scale * static_cast<float>(exp_counts[static_cast<size_t>(e)]);
        }
      }

      // 2c. Build & launch GPU-resident expert tiles first; partition peer-resident and cold experts
      int res_route_cnt = 0;
      int res_tile_cnt = 0;
      std::array<int, kMaxMoEPackedPeerDevices> peer_res_route_cnt{};
      std::array<int, kMaxMoEPackedPeerDevices> peer_res_tile_cnt{};
      std::array<std::vector<int>, kMaxMoEPackedPeerDevices> peer_res_experts_by_dev{};
      std::vector<int> cold_experts;
      cold_experts.reserve(static_cast<size_t>(num_experts));
      {
        std::lock_guard<std::mutex> state_lk(owner.state_mu);
        for (int e = 0; e < num_experts; ++e) {
          const int c = exp_counts[static_cast<size_t>(e)];
          if (c == 0) continue;
          const int off = exp_offsets[static_cast<size_t>(e)];
          const int slot = owner.host_expert_to_slot[static_cast<size_t>(e)];
          if (slot >= 0 && (slot < owner.active_physical_slots ||
                            (owner.d_borrowed_weights && slot >= owner.resident_slots))) {
            const int start_r = res_route_cnt;
            std::memcpy(h_res_sorted_routes + res_route_cnt,
                        flat_routes.data() + off,
                        static_cast<size_t>(c) * sizeof(int));
            res_route_cnt += c;
            const int n_t = (c + tile_cap - 1) / tile_cap;
            for (int t = 0; t < n_t; ++t) {
              MoEPackedTile tile{};
              tile.expert = slot;
              tile.start_route = start_r + t * tile_cap;
              tile.count = std::min(tile_cap, c - t * tile_cap);
              tile.pad = 0;
              h_res_tiles[res_tile_cnt++] = tile;
            }
          } else if (const int packed_p = use_peer_prefill ? owner.peer_expert_to_slot[static_cast<size_t>(e)] : -1;
                     packed_p >= 0 && static_cast<size_t>(packed_p >> 20) < n_prefill_peers &&
                     (packed_p & 0xFFFFF) < owner.peer_devices[static_cast<size_t>(packed_p >> 20)].resident_slots) {
            const size_t pi = static_cast<size_t>(packed_p >> 20);
            const int pslot = packed_p & 0xFFFFF;
            const bool p_use_pt = is_bf16 && owner.peer_devices[pi].bf16_tc_supported && (total_routes >= 2048);
            const int p_tcap = p_use_pt ? 64 : 8;
            peer_res_experts_by_dev[pi].push_back(e);
            const int start_r = peer_res_route_cnt[pi];
            std::memcpy(peer_engs[pi]->h_res_sorted_routes + start_r, flat_routes.data() + off,
                        static_cast<size_t>(c) * sizeof(int));
            peer_res_route_cnt[pi] += c;
            const int n_t = (c + p_tcap - 1) / p_tcap;
            for (int t = 0; t < n_t; ++t) {
              MoEPackedTile tile{};
              tile.expert = pslot;
              tile.start_route = start_r + t * p_tcap;
              tile.count = std::min(p_tcap, c - t * p_tcap);
              tile.pad = 0;
              peer_engs[pi]->h_res_tiles[peer_res_tile_cnt[pi]++] = tile;
            }
          } else {
            cold_experts.push_back(e);
          }
        }
      }
      std::array<std::vector<int>, kMaxMoEPackedPeerDevices> peer_cold_by_dev{};
      int cpu_split_route_cnt = 0;
      bool cpu_job_started = false;
      // An error return between StartJob and the Wait below must not leave the job running on this state and the
      // buffers. Capture an opaque pointer so the lambda has no anonymous-namespace subobject linkage.
      void* const cpu_split_runner_opaque = &cpu_split_runner;
      auto wait_cpu_job = gsl::finally([cpu_split_runner_opaque, &cpu_job_started]() {
        if (cpu_job_started) static_cast<MoEPackedPrefillCpuSplitRunner*>(cpu_split_runner_opaque)->Wait();
      });
      if (!in_warmup) {
        st.prefill_hit_routes.fetch_add(static_cast<uint64_t>(res_route_cnt), std::memory_order_relaxed);
        uint64_t sum_peer_routes = 0;
        for (size_t p = 0; p < n_prefill_peers; ++p) sum_peer_routes += static_cast<uint64_t>(peer_res_route_cnt[p]);
        st.prefill_peer_routes.fetch_add(sum_peer_routes, std::memory_order_relaxed);
        size_t promo_head = std::min<size_t>(cold_experts.size(), 24);
        if (promo_head > 0) {
          {
            std::lock_guard<std::mutex> state_lk(owner.state_mu);
            std::partial_sort(cold_experts.begin(), cold_experts.begin() + static_cast<ptrdiff_t>(promo_head),
                              cold_experts.end(), [&](int a, int b) {
                                return owner.expert_ema[static_cast<size_t>(a)] > owner.expert_ema[static_cast<size_t>(b)];
                              });
          }
          // The hottest cold experts stay on the primary (wave 0 and promotion); a share of the colder tail streams
          // over the peers' own PCIe links.
          constexpr size_t kPeerKeepFront = 8;
          // Peer wave staging carries no per-expert scales, so scaled layers stream every cold expert on the primary.
          const bool layer_has_scales = !owner.host_gate_up_scales.empty() || !owner.host_down_scales.empty();
          if (use_peer_prefill && !layer_has_scales && chunk_rows >= 128 && cold_experts.size() > kPeerKeepFront) {
            std::vector<int> peer_order = cold_experts;
            SortMoEPackedPeerColdTail(peer_order, 0, exp_counts.data());
            const size_t tail_n = peer_order.size() - kPeerKeepFront;
            const size_t total_peer_pct =
                (n_prefill_peers == 1) ? size_t{44}
                                       : std::min<size_t>(84, (100 * n_prefill_peers) / (n_prefill_peers + 1));
            size_t rem_peer_n = (tail_n * total_peer_pct) / 100;
            for (size_t p = 0; p < n_prefill_peers && rem_peer_n > 0 &&
                               peer_order.size() > kPeerKeepFront;
                 ++p) {
              const size_t share = (rem_peer_n + (n_prefill_peers - p) - 1) / (n_prefill_peers - p);
              const size_t take = std::min(share, peer_order.size() - kPeerKeepFront);
              if (take == 0) break;
              peer_cold_by_dev[p].assign(peer_order.end() - static_cast<ptrdiff_t>(take), peer_order.end());
              for (const int peer_exp : peer_cold_by_dev[p]) {
                const auto it = std::find(cold_experts.begin(), cold_experts.end(), peer_exp);
                if (it != cold_experts.end()) cold_experts.erase(it);
              }
              peer_order.resize(peer_order.size() - take);
              rem_peer_n -= take;
            }
          }
          promo_head = std::min<size_t>(cold_experts.size(), 24);
          if (can_cpu_split && cold_experts.size() > promo_head + 8) {
            std::sort(cold_experts.begin() + static_cast<ptrdiff_t>(promo_head), cold_experts.end(),
                      [&](int a, int b) {
                        return exp_counts[static_cast<size_t>(a)] < exp_counts[static_cast<size_t>(b)];
                      });
            const double slot_mib = static_cast<double>(st.slot_bytes) / (1024.0 * 1024.0);
            const double gpu_dma_us_per_exp = slot_mib * 39.5;
            const double cpu_base_us_per_exp = slot_mib * 21.5;
            double gpu_rem_us = static_cast<double>(res_tile_cnt) * 6.0 +
                                static_cast<double>(cold_experts.size()) * gpu_dma_us_per_exp;
            double cpu_est_us = 220.0;
            std::vector<int> cpu_experts;
            std::vector<int> cpu_offsets;
            cpu_offsets.push_back(0);
            int32_t* h_cpu_routes = cpu_split_runner.HostRoutes();
            size_t split_end = promo_head;
            for (size_t idx = promo_head; idx < cold_experts.size(); ++idx) {
              const int ce = cold_experts[idx];
              const int R = exp_counts[static_cast<size_t>(ce)];
              if (R <= 0 || R > MoEPackedPrefillCpuSplitRunner::kMaxRoutesPerExpert) break;
              if (cpu_split_route_cnt + R > MoEPackedPrefillCpuSplitRunner::kMaxCpuSplitRoutes) break;
              const double cost_e = cpu_base_us_per_exp + 3.4 * static_cast<double>(R);
              if (cpu_est_us + cost_e > gpu_rem_us - gpu_dma_us_per_exp) break;
              const int off_ce = exp_offsets[static_cast<size_t>(ce)];
              std::memcpy(h_cpu_routes + cpu_split_route_cnt, flat_routes.data() + off_ce,
                          static_cast<size_t>(R) * sizeof(int32_t));
              cpu_split_route_cnt += R;
              cpu_experts.push_back(ce);
              cpu_offsets.push_back(cpu_split_route_cnt);
              cpu_est_us += cost_e;
              gpu_rem_us -= gpu_dma_us_per_exp;
              split_end = idx + 1;
            }
            if (!cpu_experts.empty()) {
              cold_experts.erase(cold_experts.begin() + static_cast<ptrdiff_t>(promo_head),
                                 cold_experts.begin() + static_cast<ptrdiff_t>(split_end));
              cpu_split_runner.StartJob(&owner, chunk_rows, static_cast<int>(k_),
                                        std::move(cpu_experts), std::move(cpu_offsets), cpu_split_route_cnt);
              cpu_job_started = true;
            }
          }
          const size_t w0_end = std::min<size_t>(cold_experts.size(), static_cast<size_t>(wave_experts));
          if (w0_end > promo_head) {
            std::sort(cold_experts.begin() + static_cast<ptrdiff_t>(promo_head),
                      cold_experts.begin() + static_cast<ptrdiff_t>(w0_end),
                      [&](int a, int b) { return owner.ColdGatePtr(a) < owner.ColdGatePtr(b); });
          }
          if (cold_experts.size() > w0_end) {
            std::sort(cold_experts.begin() + static_cast<ptrdiff_t>(w0_end), cold_experts.end(),
                      [&](int a, int b) { return owner.ColdGatePtr(a) < owner.ColdGatePtr(b); });
          }
        }
#if defined(_WIN32)
        const std::string sync_pf_env = GetEnvironmentVar("ORT_MOE_PACKED_SYNC_PREFETCH");
        const bool explicit_sync_prefetch = (!sync_pf_env.empty() && sync_pf_env != "0");
        const bool want_chunk_prefetch =
            owner.IsDirectFileMapped() && (!owner.is_evictable_host_expert.empty() || explicit_sync_prefetch);
        if (want_chunk_prefetch && r0 == 0 && !cold_experts.empty()) {
          MEMORYSTATUSEX mem_stat{};
          mem_stat.dwLength = sizeof(mem_stat);
          if (GlobalMemoryStatusEx(&mem_stat) && mem_stat.ullAvailPhys >= (2ULL << 30)) {
            const bool fused_host =
                !owner.is_var_cptc && (owner.host_gate_exp_stride == owner.gate_exp_bytes + owner.up_exp_bytes);
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            ranges.reserve(cold_experts.size() * (fused_host ? 2 : 3));
            for (int ce : cold_experts) {
              if (fused_host) {
                ranges.push_back({const_cast<uint8_t*>(owner.host_gate_w + static_cast<size_t>(ce) * owner.host_gate_exp_stride), owner.host_gate_exp_stride});
                ranges.push_back({const_cast<uint8_t*>(owner.host_down_w + static_cast<size_t>(ce) * owner.down_exp_bytes), owner.down_exp_bytes});
              } else {
                // Per-expert pointers and sizes also cover variable-rate CPTC (141) containers (no fixed stride).
                ranges.push_back({const_cast<uint8_t*>(owner.ColdGatePtr(ce)), owner.ExpertGateBytes(ce)});
                if (owner.ExpertUpBytes(ce) > 0) {
                  ranges.push_back({const_cast<uint8_t*>(owner.ColdUpPtr(ce)), owner.ExpertUpBytes(ce)});
                }
                ranges.push_back({const_cast<uint8_t*>(owner.ColdDownPtr(ce)), owner.ExpertDownBytes(ce)});
              }
            }
            // Keep bounded-cache and explicit chunk prefetch synchronous so it always completes before
            // wave staging can call EvictUploadedHostPages on evictable experts.
            ScopedMoEPackedPrefillMemPriority low_mem_prio;
            static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0));
          }
        }
#endif
      }

      bool peer_has_work = false;
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        if (peer_res_tile_cnt[p] > 0 || !peer_cold_by_dev[p].empty()) {
          peer_has_work = true;
          break;
        }
      }
      std::array<bool, kMaxMoEPackedPeerDevices> peer_job_posted{};
      auto peer_wait_guard = gsl::finally([&]() {
        for (size_t p = 0; p < n_prefill_peers; ++p) {
          if (peer_job_posted[p] && peer_engs[p] != nullptr) {
            static_cast<void>(peer_engs[p]->Wait());
          }
        }
      });
      if (peer_has_work) {
        const int peer_wave_cap = std::min<int>(wave_experts, 16);
        for (size_t p = 0; p < n_prefill_peers; ++p) {
          if (peer_res_tile_cnt[p] <= 0 && peer_cold_by_dev[p].empty()) continue;
          MoEPackedSharedPeerPrefillEngine* peer_eng = peer_engs[p];
          std::memset(peer_eng->h_peer_scales, 0, static_cast<size_t>(total_routes) * sizeof(float));
          auto move_scales_to_peer = [&](const std::vector<int>& exps) {
            for (int pe : exps) {
              const int* rptr = flat_routes.data() + exp_offsets[static_cast<size_t>(pe)];
              const int rc = exp_counts[static_cast<size_t>(pe)];
              for (int ri = 0; ri < rc; ++ri) {
                const int r = rptr[ri];
                peer_eng->h_peer_scales[r] = h_topk_scales[r];
                h_topk_scales[r] = 0.0f;
              }
            }
          };
          move_scales_to_peer(peer_res_experts_by_dev[p]);
          move_scales_to_peer(peer_cold_by_dev[p]);
          any_pruned = true;

          const bool p_use_prefill_tiles =
              ((is_bf16 && owner.peer_devices[p].bf16_tc_supported) || is_exl3) && (total_routes >= 2048);
          const int p_tile_cap = p_use_prefill_tiles ? 64 : 8;
          const int p_res_rc = peer_res_route_cnt[p];
          const int p_res_tc = peer_res_tile_cnt[p];
          *peer_eng->h_res_num_tiles = p_res_tc;

          peer_eng->Post([&, peer_eng, p, peer_wave_cap, p_use_prefill_tiles, p_tile_cap,
                          p_res_rc, p_res_tc, chunk_rows, total_routes,
                          max_tiles_alloc, chunk_act_bytes]() -> Status {
            const auto& pd_state = owner.peer_devices[p];
            const auto& p_cold_local = peer_cold_by_dev[p];
            int prev_d = -1;
            const bool restore_d = (cudaGetDevice(&prev_d) == cudaSuccess && prev_d != pd_state.device_id);
            if (restore_d) ORT_RETURN_IF_ERROR(CUDA_CALL(cudaSetDevice(pd_state.device_id)));
            auto rg = gsl::finally([prev_d, restore_d]() {
              if (restore_d) static_cast<void>(cudaSetDevice(prev_d));
            });

            cudaStream_t ps = peer_eng->peer_stream;
            if (peer_eng->primary_consumed_recorded && peer_eng->primary_consumed_event) {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(ps, peer_eng->primary_consumed_event, 0)));
            }

            MoEPackedParams p_params = chunk_params;
            p_params.bf16_tc_supported = pd_state.bf16_tc_supported;
            p_params.gate_up_scales = pd_state.d_gate_up_scales;
            p_params.down_scales = pd_state.d_down_scales;

            uint8_t* pws = peer_eng->d_peer_ws;
            float* pd_scales = reinterpret_cast<float*>(pws);
            pws += AlignUp256(static_cast<size_t>(total_routes) * sizeof(float));
            pws += AlignUp256(static_cast<size_t>(total_routes) * sizeof(int));
            int* pd_sorted_routes = reinterpret_cast<int*>(pws);
            pws += AlignUp256(static_cast<size_t>(total_routes) * sizeof(int));
            MoEPackedTile* pd_tiles = reinterpret_cast<MoEPackedTile*>(pws);
            pws += AlignUp256(static_cast<size_t>(max_tiles_alloc) * sizeof(MoEPackedTile));
            int* pd_num_tiles = reinterpret_cast<int*>(pws);
            pws += AlignUp256(sizeof(int));
            void* pd_fc1_out = pws;
            pws += AlignUp256(static_cast<size_t>(total_routes) * inter_size * sizeof(T));
            void* pd_fc2_out = pws;

            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                peer_eng->d_peer_in, peer_eng->h_chunk_in, chunk_act_bytes, cudaMemcpyHostToDevice, ps)));
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                pd_scales, peer_eng->h_peer_scales, static_cast<size_t>(total_routes) * sizeof(float),
                cudaMemcpyHostToDevice, ps)));

            if (p_res_tc > 0) {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  pd_sorted_routes, peer_eng->h_res_sorted_routes,
                  static_cast<size_t>(p_res_rc) * sizeof(int), cudaMemcpyHostToDevice, ps)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  pd_tiles, peer_eng->h_res_tiles,
                  static_cast<size_t>(p_res_tc) * sizeof(MoEPackedTile), cudaMemcpyHostToDevice, ps)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  pd_num_tiles, peer_eng->h_res_num_tiles, sizeof(int), cudaMemcpyHostToDevice, ps)));
              ORT_RETURN_IF_ERROR(LaunchMoEPackedGroupTilesCuda(
                  ps, is_bf16, p_use_prefill_tiles, peer_eng->d_peer_in,
                  pd_state.gpu_gate_bank, pd_state.gpu_up_bank, pd_state.gpu_down_bank,
                  pd_sorted_routes, pd_tiles, pd_num_tiles, p_res_tc, p_params, pd_fc1_out, pd_fc2_out));
            }

            if (!p_cold_local.empty()) {
              auto& p_wave = MoEPackedSharedPrefillWaveStaging::ForDevice(pd_state.device_id);
              std::lock_guard<std::mutex> pw_lk(p_wave.mu);
              ORT_RETURN_IF_ERROR(p_wave.EnsureRouteCapacity(static_cast<size_t>(total_routes), true, nullptr));
              ORT_RETURN_IF_ERROR(p_wave.EnsureBankCapacity(
                  static_cast<size_t>(peer_wave_cap) * st.slot_bytes, nullptr));

              std::vector<std::pair<int, int>> p_spans;
              const int n_pcold = static_cast<int>(p_cold_local.size());
              const int first_pc = (n_pcold > peer_wave_cap) ? std::min(8, peer_wave_cap) : n_pcold;
              p_spans.emplace_back(0, first_pc);
              for (int pos = first_pc; pos < n_pcold; pos += peer_wave_cap) {
                p_spans.emplace_back(pos, std::min(peer_wave_cap, n_pcold - pos));
              }
              const int n_pwaves = static_cast<int>(p_spans.size());
              if (!in_warmup) {
                st.stream_experts.fetch_add(static_cast<uint64_t>(n_pcold), std::memory_order_relaxed);
                st.stream_waves.fetch_add(static_cast<uint64_t>(n_pwaves), std::memory_order_relaxed);
              }

              auto stage_peer_wave = [&](int pw_idx) -> Status {
                const int pb = pw_idx & 1;
                const int pe_begin = p_spans[static_cast<size_t>(pw_idx)].first;
                const int pw_cnt = p_spans[static_cast<size_t>(pw_idx)].second;
                const size_t pw_gate_b = static_cast<size_t>(pw_cnt) * st.gate_exp_bytes;
                const size_t pw_up_b = static_cast<size_t>(pw_cnt) * st.up_exp_bytes;
                const size_t pw_down_b = static_cast<size_t>(pw_cnt) * st.down_exp_bytes;
                if (p_wave.bank_in_flight[pb]) {
                  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(p_wave.h2d_done[pb])));
                }
                uint8_t* pp_gate = p_wave.pinned_bank[pb];
                uint8_t* pp_up = pp_gate + pw_gate_b;
                uint8_t* pp_down = pp_up + pw_up_b;
                peer_eng->ParallelStage(pw_cnt * 3, [&](int task_idx) {
#if defined(_WIN32)
                  ScopedMoEPackedPrefillMemPriority low_mem_prio;
#endif
                  const int ls = task_idx / 3;
                  const int bid = task_idx - ls * 3;
                  const int exp = p_cold_local[static_cast<size_t>(pe_begin + ls)];
                  if (bid == 0) {
                    std::memcpy(pp_gate + static_cast<size_t>(ls) * st.gate_exp_bytes,
                                owner.ColdGatePtr(exp), st.gate_exp_bytes);
                  } else if (bid == 1) {
                    std::memcpy(pp_up + static_cast<size_t>(ls) * st.up_exp_bytes,
                                owner.ColdUpPtr(exp), st.up_exp_bytes);
                  } else {
                    std::memcpy(pp_down + static_cast<size_t>(ls) * st.down_exp_bytes,
                                owner.ColdDownPtr(exp), st.down_exp_bytes);
                  }
                });

                int pw_route_cnt = 0;
                int pw_tile_cnt = 0;
                for (int ls = 0; ls < pw_cnt; ++ls) {
                  const int exp = p_cold_local[static_cast<size_t>(pe_begin + ls)];
                  const int c = exp_counts[static_cast<size_t>(exp)];
                  const int* rptr = flat_routes.data() + exp_offsets[static_cast<size_t>(exp)];
                  const int sr = pw_route_cnt;
                  std::memcpy(p_wave.pinned_sorted_routes[pb] + pw_route_cnt, rptr, static_cast<size_t>(c) * sizeof(int));
                  pw_route_cnt += c;
                  const int nt = (c + p_tile_cap - 1) / p_tile_cap;
                  for (int t = 0; t < nt; ++t) {
                    MoEPackedTile tile{};
                    tile.expert = ls;
                    tile.start_route = sr + t * p_tile_cap;
                    tile.count = std::min(p_tile_cap, c - t * p_tile_cap);
                    tile.pad = 0;
                    p_wave.pinned_tiles[pb][pw_tile_cnt++] = tile;
                  }
                }
                *p_wave.pinned_num_tiles[pb] = pw_tile_cnt;

                if (p_wave.bank_in_flight[pb]) {
                  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(p_wave.copy_stream, p_wave.compute_done[pb], 0)));
                }
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    p_wave.gpu_bank[pb], p_wave.pinned_bank[pb],
                    pw_gate_b + pw_up_b + pw_down_b, cudaMemcpyHostToDevice, p_wave.copy_stream)));
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    p_wave.d_wave_sorted_routes[pb], p_wave.pinned_sorted_routes[pb],
                    static_cast<size_t>(pw_route_cnt) * sizeof(int), cudaMemcpyHostToDevice, p_wave.copy_stream)));
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    p_wave.d_wave_tiles[pb], p_wave.pinned_tiles[pb],
                    static_cast<size_t>(pw_tile_cnt) * sizeof(MoEPackedTile), cudaMemcpyHostToDevice, p_wave.copy_stream)));
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    p_wave.d_wave_num_tiles[pb], p_wave.pinned_num_tiles[pb],
                    sizeof(int), cudaMemcpyHostToDevice, p_wave.copy_stream)));
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(p_wave.h2d_done[pb], p_wave.copy_stream)));
                p_wave.bank_in_flight[pb] = true;
                return Status::OK();
              };

              ORT_RETURN_IF_ERROR(stage_peer_wave(0));
              for (int pw_idx = 0; pw_idx < n_pwaves; ++pw_idx) {
                const int pb = pw_idx & 1;
                const int pe_begin = p_spans[static_cast<size_t>(pw_idx)].first;
                const int pw_cnt = p_spans[static_cast<size_t>(pw_idx)].second;
                const size_t pw_gate_b = static_cast<size_t>(pw_cnt) * st.gate_exp_bytes;
                const size_t pw_up_b = static_cast<size_t>(pw_cnt) * st.up_exp_bytes;
                int pw_routes = 0;
                for (int ls = 0; ls < pw_cnt; ++ls) {
                  pw_routes += exp_counts[static_cast<size_t>(p_cold_local[static_cast<size_t>(pe_begin + ls)])];
                }
                if (!in_warmup) {
                  st.stream_routes.fetch_add(static_cast<uint64_t>(pw_routes), std::memory_order_relaxed);
                }
                const int pw_tiles = *p_wave.pinned_num_tiles[pb];
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(ps, p_wave.h2d_done[pb], 0)));
                const uint8_t* g_b = p_wave.gpu_bank[pb];
                const uint8_t* u_b = g_b + pw_gate_b;
                const uint8_t* d_b = u_b + pw_up_b;
                ORT_RETURN_IF_ERROR(LaunchMoEPackedGroupTilesCuda(
                    ps, is_bf16, p_use_prefill_tiles, peer_eng->d_peer_in,
                    g_b, u_b, d_b,
                    p_wave.d_wave_sorted_routes[pb], p_wave.d_wave_tiles[pb], p_wave.d_wave_num_tiles[pb],
                    pw_tiles, p_params, pd_fc1_out, pd_fc2_out));
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(p_wave.compute_done[pb], ps)));
                if (pw_idx + 1 < n_pwaves) {
                  ORT_RETURN_IF_ERROR(stage_peer_wave(pw_idx + 1));
                }
              }
            }

            ORT_RETURN_IF_ERROR(LaunchMoEPackedFinalizeOnlyF32Cuda(
                ps, is_bf16, pd_fc2_out, pd_scales, chunk_rows,
                static_cast<int>(hidden_size), static_cast<int>(k_), reinterpret_cast<float*>(peer_eng->d_peer_out)));
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                peer_eng->h_chunk_out, peer_eng->d_peer_out, chunk_act_bytes * 2, cudaMemcpyDeviceToHost, ps)));
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(peer_eng->done_event, ps)));
            cudaError_t pq = cudaStreamQuery(ps);
            if (pq != cudaSuccess && pq != cudaErrorNotReady) return CUDA_CALL(pq);
            return Status::OK();
          });
          peer_job_posted[p] = true;
        }
      }

      if (res_tile_cnt > 0) {
        *h_res_num_tiles = res_tile_cnt;
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            d_sorted_routes, h_res_sorted_routes, static_cast<size_t>(res_route_cnt) * sizeof(int),
            cudaMemcpyHostToDevice, stream)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            d_tiles, h_res_tiles, static_cast<size_t>(res_tile_cnt) * sizeof(MoEPackedTile),
            cudaMemcpyHostToDevice, stream)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            d_num_tiles, h_res_num_tiles, sizeof(int), cudaMemcpyHostToDevice, stream)));
        MoEPackedParams res_params = chunk_params;
        owner.SetResidentParams(res_params);
        res_params.gate_up_scales = owner.d_res_gate_up_scales.get();
        res_params.down_scales = owner.d_res_down_scales.get();
        ORT_RETURN_IF_ERROR(LaunchMoEPackedGroupTilesCuda(
            stream, is_bf16, use_prefill_tiles, chunk_in,
            owner.gpu_gate_bank, owner.gpu_up_bank, owner.gpu_down_bank,
            d_sorted_routes, d_tiles, d_num_tiles, res_tile_cnt, res_params, d_fc1_out, d_fc2_out));
      }

      // 2d. Double-buffered streaming waves for cold experts (CPU parallel staging + H2D copy_stream + GPU Tensor-Core compute)
      // Use a fast-start 8-expert Wave 0 when num_cold > 8 so H2D + GPU compute kick off in half the latency while Wave 1
      // stages a full wave_experts batch in parallel.
      const int num_cold = in_warmup ? std::min<int>(static_cast<int>(cold_experts.size()), wave_experts)
                                     : static_cast<int>(cold_experts.size());
      for (size_t i = static_cast<size_t>(num_cold); i < cold_experts.size(); ++i) {
        const int ce = cold_experts[i];
        const int off = exp_offsets[static_cast<size_t>(ce)];
        const int c = exp_counts[static_cast<size_t>(ce)];
        for (int idx = 0; idx < c; ++idx) {
          h_topk_scales[flat_routes[static_cast<size_t>(off + idx)]] = 0.0f;
          any_pruned = true;
        }
      }
      if (any_pruned) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            d_topk_scales, h_topk_scales, static_cast<size_t>(total_routes) * sizeof(float),
            cudaMemcpyHostToDevice, stream)));
      }
      const int wave0_cap = (!in_warmup && num_cold > 8 && wave_experts >= 16) ? 8 : wave_experts;
      const int num_waves = (num_cold <= 0)
                                ? 0
                                : (num_cold <= wave0_cap
                                       ? 1
                                       : (1 + (num_cold - wave0_cap + wave_experts - 1) / wave_experts));
      auto wave_bounds = [&](int w_idx, int& e_begin, int& w_cnt) {
        if (w_idx == 0) {
          e_begin = 0;
          w_cnt = std::min(wave0_cap, num_cold);
        } else {
          e_begin = wave0_cap + (w_idx - 1) * wave_experts;
          w_cnt = std::min(wave_experts, num_cold - e_begin);
        }
      };
      if (num_waves > 0) {
        ORT_RETURN_IF_ERROR(
            wave_staging.EnsureBankCapacity(static_cast<size_t>(wave_experts) * wave_slot_cap, sess_pinned));
      }
      if (!in_warmup) {
        st.stream_experts.fetch_add(static_cast<uint64_t>(num_cold), std::memory_order_relaxed);
        st.stream_waves.fetch_add(static_cast<uint64_t>(num_waves), std::memory_order_relaxed);
      }

      auto stage_and_enqueue_wave = [&](int w_idx) -> Status {
        const int b = w_idx & 1;
        int e_begin = 0;
        int w_cnt = 0;
        wave_bounds(w_idx, e_begin, w_cnt);

        if (st.is_var_cptc) {
          if (wave_staging.bank_in_flight[b]) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(wave_staging.h2d_done[b])));
          }
          std::array<size_t, MoEPackedSharedPrefillWaveStaging::kWaveExperts> g_off{}, u_off{}, d_off{};
          size_t total_g = 0, total_u = 0, total_d = 0;
          for (int ls = 0; ls < w_cnt; ++ls) {
            const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
            g_off[static_cast<size_t>(ls)] = total_g;
            u_off[static_cast<size_t>(ls)] = total_u;
            d_off[static_cast<size_t>(ls)] = total_d;
            total_g += st.ExpertGateBytes(exp);
            total_u += st.ExpertUpBytes(exp);
            total_d += st.ExpertDownBytes(exp);
          }
          uint8_t* p_gate = wave_staging.pinned_bank[b];
          uint8_t* p_up = p_gate + total_g;
          uint8_t* p_down = p_up + total_u;
          uint8_t* g_dst = wave_staging.gpu_bank[b];
          uint8_t* u_dst = g_dst + total_g;
          uint8_t* d_dst = u_dst + total_u;
          auto* h_meta = wave_staging.pinned_wave_var_meta[b];
          std::vector<int> staged;
          staged.reserve(static_cast<size_t>(w_cnt));
          for (int ls = 0; ls < w_cnt; ++ls) {
            const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
            h_meta->gate_ptrs[ls] = g_dst + g_off[static_cast<size_t>(ls)];
            h_meta->up_ptrs[ls] = st.relu_squared ? h_meta->gate_ptrs[ls] : u_dst + u_off[static_cast<size_t>(ls)];
            h_meta->down_ptrs[ls] = d_dst + d_off[static_cast<size_t>(ls)];
            h_meta->gate_bits[ls] = st.var_expert_gate_bits[static_cast<size_t>(exp)];
            h_meta->down_bits[ls] = st.var_expert_down_bits[static_cast<size_t>(exp)];
            if (!owner.IsColdPinned(exp)) staged.push_back(ls);
          }
          if (!staged.empty()) {
            MoEPackedParallelPool::Instance().ParallelFor(
                st.cpu_threads, static_cast<int>(staged.size()) * 3, [&](int task_idx) {
                  const int ls = staged[static_cast<size_t>(task_idx / 3)];
                  const int bank_id = task_idx % 3;
                  const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
                  if (bank_id == 0) {
                    std::memcpy(p_gate + g_off[static_cast<size_t>(ls)], owner.ColdGatePtr(exp),
                                st.ExpertGateBytes(exp));
                  } else if (bank_id == 1) {
                    std::memcpy(p_up + u_off[static_cast<size_t>(ls)], owner.ColdUpPtr(exp),
                                st.ExpertUpBytes(exp));
                  } else {
                    std::memcpy(p_down + d_off[static_cast<size_t>(ls)], owner.ColdDownPtr(exp),
                                st.ExpertDownBytes(exp));
                  }
                });
            if (!in_warmup) {
              st.stream_staged_experts.fetch_add(static_cast<uint64_t>(staged.size()), std::memory_order_relaxed);
            }
          }
          if (!st.host_gate_up_scales.empty()) {
            for (int ls = 0; ls < w_cnt; ++ls) {
              wave_staging.pinned_wave_gu_scales[b][ls] =
                  st.host_gate_up_scales[static_cast<size_t>(cold_experts[static_cast<size_t>(e_begin + ls)])];
            }
          }
          if (!st.host_down_scales.empty()) {
            for (int ls = 0; ls < w_cnt; ++ls) {
              wave_staging.pinned_wave_dn_scales[b][ls] =
                  st.host_down_scales[static_cast<size_t>(cold_experts[static_cast<size_t>(e_begin + ls)])];
            }
          }
          int w_route_cnt = 0;
          int w_tile_cnt = 0;
          for (int ls = 0; ls < w_cnt; ++ls) {
            const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
            const int off = exp_offsets[static_cast<size_t>(exp)];
            const int c = exp_counts[static_cast<size_t>(exp)];
            const int start_r = w_route_cnt;
            std::memcpy(wave_staging.pinned_sorted_routes[b] + w_route_cnt,
                        flat_routes.data() + off, static_cast<size_t>(c) * sizeof(int));
            w_route_cnt += c;
            const int n_t = (c + tile_cap - 1) / tile_cap;
            for (int t = 0; t < n_t; ++t) {
              MoEPackedTile tile{};
              tile.expert = ls;
              tile.start_route = start_r + t * tile_cap;
              tile.count = std::min(tile_cap, c - t * tile_cap);
              tile.pad = 0;
              wave_staging.pinned_tiles[b][w_tile_cnt++] = tile;
            }
          }
          *wave_staging.pinned_num_tiles[b] = w_tile_cnt;
          if (wave_staging.bank_in_flight[b]) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(wave_staging.copy_stream, wave_staging.compute_done[b], 0)));
          }
          if (staged.size() == static_cast<size_t>(w_cnt)) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                wave_staging.gpu_bank[b], wave_staging.pinned_bank[b],
                total_g + total_u + total_d, cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          } else {
            for (int ls = 0; ls < w_cnt; ++ls) {
              const int exp = cold_experts[static_cast<size_t>(e_begin + ls)];
              const bool pinned = owner.IsColdPinned(exp);
              const uint8_t* sg = pinned ? owner.ColdGatePtr(exp) : (p_gate + g_off[static_cast<size_t>(ls)]);
              const uint8_t* su = pinned ? owner.ColdUpPtr(exp) : (p_up + u_off[static_cast<size_t>(ls)]);
              const uint8_t* sd = pinned ? owner.ColdDownPtr(exp) : (p_down + d_off[static_cast<size_t>(ls)]);
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  g_dst + g_off[static_cast<size_t>(ls)], sg, st.ExpertGateBytes(exp),
                  cudaMemcpyHostToDevice, wave_staging.copy_stream)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  u_dst + u_off[static_cast<size_t>(ls)], su, st.ExpertUpBytes(exp),
                  cudaMemcpyHostToDevice, wave_staging.copy_stream)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  d_dst + d_off[static_cast<size_t>(ls)], sd, st.ExpertDownBytes(exp),
                  cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            }
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
              wave_staging.d_wave_var_meta[b], h_meta, sizeof(MoEPackedSharedPrefillWaveStaging::WaveVarMeta),
              cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
              wave_staging.d_wave_sorted_routes[b], wave_staging.pinned_sorted_routes[b],
              static_cast<size_t>(w_route_cnt) * sizeof(int), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
              wave_staging.d_wave_tiles[b], wave_staging.pinned_tiles[b],
              static_cast<size_t>(w_tile_cnt) * sizeof(MoEPackedTile), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
              wave_staging.d_wave_num_tiles[b], wave_staging.pinned_num_tiles[b],
              sizeof(int), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          if (!st.host_gate_up_scales.empty()) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                wave_staging.d_wave_gu_scales[b], wave_staging.pinned_wave_gu_scales[b],
                static_cast<size_t>(w_cnt) * sizeof(float), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          }
          if (!st.host_down_scales.empty()) {
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                wave_staging.d_wave_dn_scales[b], wave_staging.pinned_wave_dn_scales[b],
                static_cast<size_t>(w_cnt) * sizeof(float), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(wave_staging.h2d_done[b], wave_staging.copy_stream)));
          wave_staging.bank_in_flight[b] = true;
          return Status::OK();
        }

        const size_t w_gate_bytes = static_cast<size_t>(w_cnt) * st.gate_exp_bytes;
        const size_t w_up_bytes = static_cast<size_t>(w_cnt) * st.up_exp_bytes;
        const size_t w_down_bytes = static_cast<size_t>(w_cnt) * st.down_exp_bytes;

        // Experts with a pinned host copy (a Host-VMM slot or a registered file span) are copied to the GPU straight
        // from it; the CPU first copies the file-backed ones into this wave's pinned bank, at their wave positions.
        std::vector<int> staged;
        for (int local_s = 0; local_s < w_cnt; ++local_s) {
          if (!owner.IsColdPinned(cold_experts[static_cast<size_t>(e_begin + local_s)])) staged.push_back(local_s);
        }

        if (wave_staging.bank_in_flight[b]) {
          // Wait for copy_stream's previous H2D read of pinned_sorted_routes[b]/pinned_bank[b] (from 2 waves ago).
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventSynchronize(wave_staging.h2d_done[b])));
        }

        uint8_t* p_gate = wave_staging.pinned_bank[b];
        uint8_t* p_up = p_gate + w_gate_bytes;
        uint8_t* p_down = p_up + w_up_bytes;
        if (!staged.empty()) {
          const int num_tasks = static_cast<int>(staged.size()) * 3;
          MoEPackedParallelPool::Instance().ParallelFor(st.cpu_threads, num_tasks, [&](int task_idx) {
            const int local_s = staged[static_cast<size_t>(task_idx / 3)];
            const int bank_id = task_idx % 3;
            const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
            if (bank_id == 0) {
              std::memcpy(p_gate + static_cast<size_t>(local_s) * st.gate_exp_bytes,
                          owner.ColdGatePtr(exp), st.gate_exp_bytes);
            } else if (bank_id == 1) {
              std::memcpy(p_up + static_cast<size_t>(local_s) * st.up_exp_bytes,
                          owner.ColdUpPtr(exp), st.up_exp_bytes);
            } else {
              std::memcpy(p_down + static_cast<size_t>(local_s) * st.down_exp_bytes,
                          owner.ColdDownPtr(exp), st.down_exp_bytes);
            }
          });
          if (!in_warmup) {
            st.stream_staged_experts.fetch_add(static_cast<uint64_t>(staged.size()), std::memory_order_relaxed);
          }
          if (!owner.is_evictable_host_expert.empty() &&
              (owner.host_cache_slots > 0 || AvailablePhysicalMemoryBytes() < (3ULL << 30))) {
            std::vector<int32_t> wave_evictable_experts;
            for (int local_s = 0; local_s < w_cnt; ++local_s) {
              const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
              if (exp >= 0 && static_cast<size_t>(exp) < owner.is_evictable_host_expert.size() &&
                  owner.is_evictable_host_expert[static_cast<size_t>(exp)] != 0) {
                wave_evictable_experts.push_back(exp);
              }
            }
            if (!wave_evictable_experts.empty()) {
              onnxruntime::cuda::QMoESessionController::EvictUploadedHostPages(
                  owner.source_desc, wave_evictable_experts);
            }
          }
        }
        if (!st.host_gate_up_scales.empty()) {
          for (int local_s = 0; local_s < w_cnt; ++local_s) {
            const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
            wave_staging.pinned_wave_gu_scales[b][local_s] = st.host_gate_up_scales[static_cast<size_t>(exp)];
          }
        }
        if (!st.host_down_scales.empty()) {
          for (int local_s = 0; local_s < w_cnt; ++local_s) {
            const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
            wave_staging.pinned_wave_dn_scales[b][local_s] = st.host_down_scales[static_cast<size_t>(exp)];
          }
        }

        int w_route_cnt = 0;
        int w_tile_cnt = 0;
        for (int local_s = 0; local_s < w_cnt; ++local_s) {
          const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
          const int off = exp_offsets[static_cast<size_t>(exp)];
          const int c = exp_counts[static_cast<size_t>(exp)];
          const int start_r = w_route_cnt;
          std::memcpy(wave_staging.pinned_sorted_routes[b] + w_route_cnt,
                      flat_routes.data() + off,
                      static_cast<size_t>(c) * sizeof(int));
          w_route_cnt += c;
          const int n_t = (c + tile_cap - 1) / tile_cap;
          for (int t = 0; t < n_t; ++t) {
            MoEPackedTile tile{};
            tile.expert = local_s;
            tile.start_route = start_r + t * tile_cap;
            tile.count = std::min(tile_cap, c - t * tile_cap);
            tile.pad = 0;
            wave_staging.pinned_tiles[b][w_tile_cnt++] = tile;
          }
        }
        *wave_staging.pinned_num_tiles[b] = w_tile_cnt;

        if (wave_staging.bank_in_flight[b]) {
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(wave_staging.copy_stream, wave_staging.compute_done[b], 0)));
        }
        if (staged.size() == static_cast<size_t>(w_cnt)) {
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
              wave_staging.gpu_bank[b], wave_staging.pinned_bank[b],
              w_gate_bytes + w_up_bytes + w_down_bytes,
              cudaMemcpyHostToDevice, wave_staging.copy_stream)));
        } else {
          uint8_t* g_dst = wave_staging.gpu_bank[b];
          uint8_t* u_dst = g_dst + w_gate_bytes;
          uint8_t* d_dst = u_dst + w_up_bytes;
          const auto sources = [&](int local_s) -> std::array<const uint8_t*, 3> {
            const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
            if (owner.IsColdPinned(exp)) return {owner.ColdGatePtr(exp), owner.ColdUpPtr(exp), owner.ColdDownPtr(exp)};
            const size_t s = static_cast<size_t>(local_s);
            return {p_gate + s * st.gate_exp_bytes, p_up + s * st.up_exp_bytes, p_down + s * st.down_exp_bytes};
          };
          for (int local_s = 0; local_s < w_cnt;) {
            const auto src0 = sources(local_s);
            int run_len = 1;
            while (local_s + run_len < w_cnt) {
              const auto next = sources(local_s + run_len);
              if (next[0] != src0[0] + static_cast<size_t>(run_len) * st.gate_exp_bytes ||
                  next[1] != src0[1] + static_cast<size_t>(run_len) * st.up_exp_bytes ||
                  next[2] != src0[2] + static_cast<size_t>(run_len) * st.down_exp_bytes) {
                break;
              }
              ++run_len;
            }
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                g_dst + static_cast<size_t>(local_s) * st.gate_exp_bytes,
                src0[0],
                static_cast<size_t>(run_len) * st.gate_exp_bytes,
                cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                u_dst + static_cast<size_t>(local_s) * st.up_exp_bytes,
                src0[1],
                static_cast<size_t>(run_len) * st.up_exp_bytes,
                cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                d_dst + static_cast<size_t>(local_s) * st.down_exp_bytes,
                src0[2],
                static_cast<size_t>(run_len) * st.down_exp_bytes,
                cudaMemcpyHostToDevice, wave_staging.copy_stream)));
            local_s += run_len;
          }
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            wave_staging.d_wave_sorted_routes[b], wave_staging.pinned_sorted_routes[b],
            static_cast<size_t>(w_route_cnt) * sizeof(int),
            cudaMemcpyHostToDevice, wave_staging.copy_stream)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            wave_staging.d_wave_tiles[b], wave_staging.pinned_tiles[b],
            static_cast<size_t>(w_tile_cnt) * sizeof(MoEPackedTile),
            cudaMemcpyHostToDevice, wave_staging.copy_stream)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            wave_staging.d_wave_num_tiles[b], wave_staging.pinned_num_tiles[b],
            sizeof(int), cudaMemcpyHostToDevice, wave_staging.copy_stream)));
        if (!st.host_gate_up_scales.empty()) {
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
              wave_staging.d_wave_gu_scales[b], wave_staging.pinned_wave_gu_scales[b],
              static_cast<size_t>(w_cnt) * sizeof(float),
              cudaMemcpyHostToDevice, wave_staging.copy_stream)));
        }
        if (!st.host_down_scales.empty()) {
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
              wave_staging.d_wave_dn_scales[b], wave_staging.pinned_wave_dn_scales[b],
              static_cast<size_t>(w_cnt) * sizeof(float),
              cudaMemcpyHostToDevice, wave_staging.copy_stream)));
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(wave_staging.h2d_done[b], wave_staging.copy_stream)));
        wave_staging.bank_in_flight[b] = true;
        return Status::OK();
      };

      if (num_waves > 0) {
        ORT_RETURN_IF_ERROR(stage_and_enqueue_wave(0));
      }
      for (int w_idx = 0; w_idx < num_waves; ++w_idx) {
        const int b = w_idx & 1;
        int e_begin = 0;
        int w_cnt = 0;
        wave_bounds(w_idx, e_begin, w_cnt);
        const size_t w_gate_bytes = static_cast<size_t>(w_cnt) * st.gate_exp_bytes;
        const size_t w_up_bytes = static_cast<size_t>(w_cnt) * st.up_exp_bytes;

        int w_route_cnt = 0;
        for (int local_s = 0; local_s < w_cnt; ++local_s) {
          const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
          w_route_cnt += exp_counts[static_cast<size_t>(exp)];
        }
        const int w_tile_cnt = *wave_staging.pinned_num_tiles[b];
        if (!in_warmup) {
          st.stream_routes.fetch_add(static_cast<uint64_t>(w_route_cnt), std::memory_order_relaxed);
        }

        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(stream, wave_staging.h2d_done[b], 0)));
        const uint8_t* g_bank = wave_staging.gpu_bank[b];
        const uint8_t* u_bank = g_bank + w_gate_bytes;
        const uint8_t* d_bank = u_bank + w_up_bytes;
        MoEPackedParams wave_params = chunk_params;
        wave_params.gate_up_scales = st.host_gate_up_scales.empty() ? nullptr : wave_staging.d_wave_gu_scales[b];
        wave_params.down_scales = st.host_down_scales.empty() ? nullptr : wave_staging.d_wave_dn_scales[b];
        if (st.is_var_cptc) {
          wave_params.var_gate_ptrs = wave_staging.d_wave_var_meta[b]->gate_ptrs;
          wave_params.var_up_ptrs = wave_staging.d_wave_var_meta[b]->up_ptrs;
          wave_params.var_down_ptrs = wave_staging.d_wave_var_meta[b]->down_ptrs;
          wave_params.var_gate_bits = wave_staging.d_wave_var_meta[b]->gate_bits;
          wave_params.var_down_bits = wave_staging.d_wave_var_meta[b]->down_bits;
        }
        ORT_RETURN_IF_ERROR(LaunchMoEPackedGroupTilesCuda(
            stream, is_bf16, use_prefill_tiles, chunk_in,
            g_bank, u_bank, d_bank,
            wave_staging.d_wave_sorted_routes[b], wave_staging.d_wave_tiles[b], wave_staging.d_wave_num_tiles[b],
            w_tile_cnt, wave_params, d_fc1_out, d_fc2_out));

        static const bool disable_prefill_promo = []() {
          const std::string v = GetEnvironmentVar("ORT_MOE_PACKED_PREFILL_PROMOTE");
          return v == "0" || v == "false" || v == "off";
        }();
        // Adaptive D2D Wave-0 promotion seeds the prompt's domain-specific hot experts into the dynamic tail slots.
        if (!in_warmup && !owner.is_var_cptc && owner.is_adaptive && !disable_prefill_promo &&
            owner.active_physical_slots > 16 && w_idx == 0) {
          std::lock_guard<std::mutex> state_lk(owner.state_mu);
          const int base_evict_floor = std::max<int>(16, (owner.active_physical_slots * 3) / 8);
          const int min_evict_slot =
              owner.vmm_resident_buf ? std::max<int>(owner.core_slots, base_evict_floor) : base_evict_floor;
          const bool domain_already_seeded = (owner.total_promotions.load(std::memory_order_relaxed) >= 16);
          const int max_wave_promos = domain_already_seeded ? 4 : 24;
          const float promo_margin = domain_already_seeded ? 1.2f : 0.3f;
          std::vector<uint8_t> slot_claimed(static_cast<size_t>(owner.active_physical_slots), 0);
          int promoted_in_wave = 0;
          for (int local_s = 0; local_s < w_cnt && promoted_in_wave < max_wave_promos; ++local_s) {
            const int exp = cold_experts[static_cast<size_t>(e_begin + local_s)];
            if (owner.host_expert_to_slot[static_cast<size_t>(exp)] >= 0) continue;
            const size_t cand_routes = static_cast<size_t>(exp_counts[static_cast<size_t>(exp)]);
            const float cand_score = owner.expert_ema[static_cast<size_t>(exp)];
            if (cand_score < 1.2f || cand_routes < 2) continue;
            int best_victim_slot = -1;
            float lowest_score = cand_score - promo_margin;
            for (int vs = min_evict_slot; vs < owner.active_physical_slots; ++vs) {
              if (slot_claimed[static_cast<size_t>(vs)]) continue;
              const int v_exp = owner.slot_to_expert[static_cast<size_t>(vs)];
              if (v_exp == MoEPackedOffloadState::kLentSlot) continue;
              if (v_exp >= 0 && v_exp < owner.num_experts &&
                  static_cast<size_t>(exp_counts[static_cast<size_t>(v_exp)]) * 4 <= cand_routes &&
                  owner.expert_ema[static_cast<size_t>(v_exp)] < lowest_score) {
                lowest_score = owner.expert_ema[static_cast<size_t>(v_exp)];
                best_victim_slot = vs;
              }
            }
            if (best_victim_slot >= 0) {
              slot_claimed[static_cast<size_t>(best_victim_slot)] = 1;
              const int v_exp = owner.slot_to_expert[static_cast<size_t>(best_victim_slot)];
              if (v_exp >= 0 && v_exp < owner.num_experts && owner.HasHostVmm() && !owner.GetHostSlot(v_exp)) {
                const bool incoming_pinned = static_cast<bool>(owner.GetHostSlot(exp));
                auto slot = incoming_pinned ? owner.TakeHostSlot() : MoEPackedOffloadState::HostSlot{};
                if (!slot) {
                  slot = owner.TakeColderHostSlot(
                      v_exp, [&](int e) { return exp_counts[static_cast<size_t>(e)] > 0; });
                }
                if (slot) {
                  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                      slot.gate,
                      owner.gpu_gate_bank + static_cast<size_t>(best_victim_slot) * st.gate_exp_bytes,
                      st.gate_exp_bytes, cudaMemcpyDeviceToHost, stream)));
                  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                      slot.up,
                      owner.gpu_up_bank + static_cast<size_t>(best_victim_slot) * st.up_exp_bytes,
                      st.up_exp_bytes, cudaMemcpyDeviceToHost, stream)));
                  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                      slot.down,
                      owner.gpu_down_bank + static_cast<size_t>(best_victim_slot) * st.down_exp_bytes,
                      st.down_exp_bytes, cudaMemcpyDeviceToHost, stream)));
                  owner.host_slots[v_exp] = slot;
                  if (incoming_pinned) owner.free_host_slots.push_back(std::exchange(owner.host_slots[exp], {}));
                }
              }
              if (v_exp >= 0) owner.host_expert_to_slot[static_cast<size_t>(v_exp)] = -1;
              if (v_exp >= 0) owner.WarmIfMapped(v_exp);
              owner.host_expert_to_slot[static_cast<size_t>(exp)] = best_victim_slot;
              owner.slot_to_expert[static_cast<size_t>(best_victim_slot)] = exp;
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  owner.gpu_gate_bank + static_cast<size_t>(best_victim_slot) * st.gate_exp_bytes,
                  g_bank + static_cast<size_t>(local_s) * st.gate_exp_bytes,
                  st.gate_exp_bytes, cudaMemcpyDeviceToDevice, stream)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  owner.gpu_up_bank + static_cast<size_t>(best_victim_slot) * st.up_exp_bytes,
                  u_bank + static_cast<size_t>(local_s) * st.up_exp_bytes,
                  st.up_exp_bytes, cudaMemcpyDeviceToDevice, stream)));
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  owner.gpu_down_bank + static_cast<size_t>(best_victim_slot) * st.down_exp_bytes,
                  d_bank + static_cast<size_t>(local_s) * st.down_exp_bytes,
                  st.down_exp_bytes, cudaMemcpyDeviceToDevice, stream)));
              if (owner.d_res_gate_up_scales && !st.host_gate_up_scales.empty()) {
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    owner.d_res_gate_up_scales.get() + best_victim_slot,
                    wave_staging.d_wave_gu_scales[b] + local_s,
                    sizeof(float), cudaMemcpyDeviceToDevice, stream)));
              }
              if (owner.d_res_down_scales && !st.host_down_scales.empty()) {
                ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                    owner.d_res_down_scales.get() + best_victim_slot,
                    wave_staging.d_wave_dn_scales[b] + local_s,
                    sizeof(float), cudaMemcpyDeviceToDevice, stream)));
              }
              ++promoted_in_wave;
              owner.total_promotions.fetch_add(1, std::memory_order_relaxed);
            }
          }
          if (promoted_in_wave > 0) {
            const size_t tbl_bytes = static_cast<size_t>(owner.num_experts) * sizeof(int32_t);
            if (owner.h_decode_pinned != nullptr && owner.num_experts <= 512) {
              std::memcpy(owner.h_decode_pinned->staged_expert_to_slot, owner.host_expert_to_slot.data(), tbl_bytes);
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
                  owner.d_expert_to_slot.get(), owner.h_decode_pinned->staged_expert_to_slot,
                  tbl_bytes, cudaMemcpyHostToDevice, stream)));
            } else {
              ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpy(
                  owner.d_expert_to_slot.get(), owner.host_expert_to_slot.data(),
                  tbl_bytes, cudaMemcpyHostToDevice)));
            }
          }
        }

        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(wave_staging.compute_done[b], stream)));
        // Stage and enqueue Wave w_idx + 1 on CPU + copy_stream IN PARALLEL while GPU executes Wave w_idx on stream!
        if (w_idx + 1 < num_waves) {
          ORT_RETURN_IF_ERROR(stage_and_enqueue_wave(w_idx + 1));
        }
      }

      IAllocatorUniquePtr<uint8_t> cpu_split_dev_ws;
      if (cpu_split_route_cnt > 0) {
        cpu_split_runner.Wait();
        const size_t fc2_bytes = AlignUp256(
            static_cast<size_t>(cpu_split_route_cnt) * static_cast<size_t>(hidden_size) * sizeof(uint16_t));
        const size_t idx_bytes = AlignUp256(static_cast<size_t>(cpu_split_route_cnt) * sizeof(int32_t));
        cpu_split_dev_ws = GetScratchBuffer<uint8_t>(fc2_bytes + idx_bytes, GetComputeStream(context));
        uint8_t* d_cpu_fc2 = cpu_split_dev_ws.get();
        int32_t* d_cpu_routes = reinterpret_cast<int32_t*>(d_cpu_fc2 + fc2_bytes);
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            d_cpu_fc2, cpu_split_runner.HostFc2Bf16(),
            static_cast<size_t>(cpu_split_route_cnt) * static_cast<size_t>(hidden_size) * sizeof(uint16_t),
            cudaMemcpyHostToDevice, stream)));
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
            d_cpu_routes, cpu_split_runner.HostRoutes(),
            static_cast<size_t>(cpu_split_route_cnt) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream)));
        ORT_RETURN_IF_ERROR(LaunchMoEPackedScatterRoutesCuda(
            stream, is_bf16, d_cpu_fc2, d_cpu_routes, cpu_split_route_cnt,
            static_cast<int>(hidden_size), d_fc2_out));
      }

      // 2e. Finalize combine across all routes (resident + streamed waves + CPU split). Peer partials are FP32 and are
      // added inside the finalize so the output is rounded once, as on a single GPU.
      MoEPackedPeerPartials peer_partials{};
      std::array<size_t, kMaxMoEPackedPeerDevices> consumed_peers{};
      for (size_t p = 0; p < n_prefill_peers; ++p) {
        if (!peer_job_posted[p] || peer_engs[p] == nullptr) continue;
        peer_job_posted[p] = false;
        ORT_RETURN_IF_ERROR(peer_engs[p]->Wait());
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(stream, peer_engs[p]->done_event, 0)));
        consumed_peers[static_cast<size_t>(peer_partials.count)] = p;
        peer_partials.ptr[peer_partials.count++] = static_cast<const float*>(peer_engs[p]->d_chunk_out_on_primary);
      }
      if (peer_partials.count > 0) {
        ORT_RETURN_IF_ERROR(LaunchMoEPackedFinalizeWithPeerPartialsCuda(
            stream, is_bf16, d_fc2_out, d_topk_scales, chunk_rows,
            static_cast<int>(hidden_size), static_cast<int>(k_), peer_partials, chunk_out));
        for (int i = 0; i < peer_partials.count; ++i) {
          auto* eng = peer_engs[consumed_peers[static_cast<size_t>(i)]];
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(eng->primary_consumed_event, stream)));
          eng->primary_consumed_recorded = true;
        }
      } else {
        ORT_RETURN_IF_ERROR(LaunchMoEPackedFinalizeOnlyCuda(
            stream, is_bf16, d_fc2_out, d_topk_scales, chunk_rows,
            static_cast<int>(hidden_size), static_cast<int>(k_), chunk_out));
      }
      if (!use_pinned_routes) {
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamSynchronize(stream)));
      }
    }
    if (use_pinned_routes) {
      ORT_RETURN_IF_ERROR(wave_staging.RecordUse(stream));
    }
    prefill_completed_ok = true;
    return Status::OK();
  }

  // Process in chunks of at most 2048 rows so workspace stays compact during large prefills.
  const int64_t max_chunk = std::min<int64_t>(num_rows, kMoEPackedMaxChunkRows);
  const int64_t max_routes = max_chunk * k_;
  const int64_t max_tiles = max_routes <= 128 ? max_routes : (max_routes + 7) / 8 + num_experts;
  ORT_RETURN_IF_NOT((hidden_size + 7) / 8 <= GetDeviceProp().maxGridSize[0] &&
                        (inter_size + 7) / 8 <= GetDeviceProp().maxGridSize[0] &&
                        max_tiles <= GetDeviceProp().maxGridSize[1] &&
                        max_chunk <= GetDeviceProp().maxGridSize[1],
                    "MoEPacked dimensions exceed the CUDA grid limits");

  MoEPackedParams max_params{};
  max_params.num_rows = static_cast<int>(max_chunk);
  max_params.num_experts = static_cast<int>(num_experts);
  max_params.hidden_size = static_cast<int>(hidden_size);
  max_params.inter_size = static_cast<int>(inter_size);
  max_params.k = static_cast<int>(k_);
  max_params.normalize_routing_weights = (normalize_routing_weights_ != 0);
  max_params.routed_scaling_factor = routed_scaling_factor_;
  max_params.routing_epsilon = routing_epsilon_;
  max_params.bf16_tc_supported = bf16_tc_supported_;
  max_params.sm90_wgmma_supported = sm90_wgmma_supported_;
  max_params.relu_squared = relu_squared;
  max_params.relu2_softcap = relu2_softcap_;
  max_params.situ_activation = situ_activation;
  max_params.situ_beta = situ_beta_;
  max_params.situ_linear_beta = situ_linear_beta_;
  max_params.sigmoid_routing = sigmoid_routing;
  max_params.router_is_float = router_probs->IsDataType<float>();
  max_params.router_bias = router_bias ? router_bias->Data<float>() : nullptr;
  max_params.gate_up_scales = gate_up_scales ? gate_up_scales->Data<float>() : nullptr;
  max_params.down_scales = down_scales ? down_scales->Data<float>() : nullptr;
  max_params.gate_type = static_cast<int>(gate_type_);
  max_params.up_type = static_cast<int>(relu_squared ? gate_type_ : up_type_);
  max_params.down_type = static_cast<int>(down_type_);
  max_params.gate_row_bytes = exp_gate_rb;
  max_params.up_row_bytes = exp_up_rb;
  max_params.down_row_bytes = exp_down_rb;
  max_params.gate_exp_stride_bytes = (fused_gate_up ? 2 : 1) * inter_size * exp_gate_rb;
  max_params.up_exp_stride_bytes = fused_gate_up ? max_params.gate_exp_stride_bytes : (inter_size * exp_up_rb);
  if (is_var_cptc) {
    max_params.var_gate_ptrs = active_var_g_ptrs;
    max_params.var_up_ptrs = active_var_u_ptrs;
    max_params.var_down_ptrs = active_var_d_ptrs;
    max_params.var_gate_bits = active_var_g_bits;
    max_params.var_down_bits = active_var_d_bits;
  }

  size_t ws_bytes = 0;
  ORT_RETURN_IF_ERROR(GetMoEPackedWorkspaceBytes(max_params, sizeof(T), MoEPackedWorkspaceMode::FullDispatch, ws_bytes));
  Tensor* output = context->Output(0, in_shape);
  if (num_rows == 0) return Status::OK();
  auto workspace = GetScratchBuffer<uint8_t>(ws_bytes, GetComputeStream(context));

  const uint8_t* in_bytes = static_cast<const uint8_t*>(input->DataRaw());
  const uint8_t* rp_bytes = static_cast<const uint8_t*>(router_probs->DataRaw());
  uint8_t* out_bytes = static_cast<uint8_t*>(output->MutableDataRaw());
  const uint8_t* up_base = up_w ? up_w->Data<uint8_t>()
                                : (gate_w->Data<uint8_t>() + static_cast<size_t>(fused_gate_up ? (inter_size * exp_gate_rb) : 0));

  const int64_t* d_active_rows = (num_rows <= 32) ? onnxruntime::cuda::CapturedDecodeActiveRows(Stream(context)) : nullptr;
  for (int64_t r0 = 0; r0 < num_rows;) {
    const int64_t chunk_rows = std::min<int64_t>(kMoEPackedMaxChunkRows, num_rows - r0);
    MoEPackedParams chunk_params = max_params;
    chunk_params.num_rows = static_cast<int>(chunk_rows);
    const size_t input_offset = SafeInt<size_t>(r0) * hidden_size * sizeof(T);
    const size_t router_offset = SafeInt<size_t>(r0) * num_experts * router_probs->DataType()->Size();
    chunk_params.router_weights =
        router_weights ? static_cast<const uint8_t*>(router_weights->DataRaw()) + router_offset : nullptr;
    ORT_RETURN_IF_ERROR(LaunchMoEPackedCuda(
        Stream(context),
        is_bf16,
        in_bytes + input_offset,
        rp_bytes + router_offset,
        gate_w->Data<uint8_t>(),
        up_base,
        down_w->Data<uint8_t>(),
        chunk_params,
        workspace.get(),
        out_bytes + input_offset,
        d_active_rows));
    r0 += chunk_rows;
  }

  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
