// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Plan selection for GatedDeltaNet, modeled on the cuDNN frontend's execution flow:
// a heuristic picks an engine, the engine reports its workspace requirement, and execution
// binds a variant pack of pointers.
//
// cuDNN itself cannot serve as a backend here: its GDN/KDA graph nodes exist only in the
// Python frontend (`python/cudnn/linear_attention/`, nothing in `include/`) and its FROST
// engines refuse anything below SM100. `Engine::kCudnn` is therefore reserved, not wired.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net {

enum class UpdateRule : int { kLinear = 0,
                              kGated = 1,
                              kDelta = 2,
                              kGatedDelta = 3 };
enum class GateActivation : int { kNone = 0,
                                  kSoftplusDecay = 1,
                                  kSigmoidDecay = 2 };
enum class BetaActivation : int { kNone = 0,
                                  kSigmoid = 1 };

// Element type of the q/k/v/output tensors. The state is always float.
enum class IoType : int { kFloat = 0,
                          kFloat16 = 1,
                          kBFloat16 = 2 };

// Intermediate precision mode for BF16 GatedDeltaNet chunked and split-chunked prefill engines.
enum class Bf16Precision : int {
  kFp32 = 0,  // 3-slice BF16 state/update + exact FP32 extreme-column fallback (default)
  kFp16 = 1,  // 1-slice FP16 internal MMA tiles when within safe FP16 range
  kBf16 = 2,  // 1-slice native BF16 internal MMA tiles
};

inline constexpr const char* kGatedDeltaNetBf16PrecisionConfig =
    "ep.cuda.gated_delta_net_bf16_precision";
inline constexpr const char* kGatedDeltaNetBf16PrecisionEnv = "ORT_GDN_BF16_PRECISION";

enum class Engine : int {
  kAuto = 0,
  kChunked = 1,       // fused tensor-core chunked scan; prefill
  kRecurrent = 2,     // sequential per-token recurrence; decode / speculative verify
  kCudnn = 3,         // reserved: SM100-only and C++-inaccessible today
  kChunkedSplit = 4,  // chunked scan split into a token-parallel prepare and a state-only scan
};

inline constexpr int kChunkedMinTokens = 32;

const char* EngineName(Engine e);
Engine EngineFromName(const std::string& name);
const char* Bf16PrecisionName(Bf16Precision p);
bool TryParseBf16Precision(const std::string& name, Bf16Precision* out);

// Everything that can change the generated code or the launch geometry. Two calls with
// equal descriptors may share a plan.
struct Descriptor {
  int64_t total_tokens = 0;
  int batch = 0;
  int num_heads_q = 0;
  int num_heads_k = 0;
  int num_heads_v = 0;
  int head_size_qk = 0;
  int head_size_v = 0;
  int chunk_size = 64;
  int state_update_capacity = 0;
  bool state_update_active = false;
  bool tree_verify = false;
  UpdateRule update_rule = UpdateRule::kGatedDelta;
  GateActivation gate_activation = GateActivation::kNone;
  BetaActivation beta_activation = BetaActivation::kNone;
  float gate_lower_bound = -5.0f;
  IoType io_type = IoType::kFloat16;
  bool qk_l2_norm = false;
  bool decay_per_key_dim = false;
  bool dt_bias_per_key_dim = false;
  bool ragged = false;  // cu_seqlens supplied
  // Benchmarking override. kAuto lets the heuristic choose.
  Engine preferred_engine = Engine::kAuto;
  Bf16Precision bf16_precision = Bf16Precision::kFp32;
  // float16 KDA prefill: protect oversized FP32 state and query factors narrowed to zero with a representable output
  // contribution. false rounds the state/factors to float16 for every tensor-core product.
  bool fp16_state_guard = true;
  int sm_major = 0;
  int sm_minor = 0;
};

struct Plan {
  Engine engine = Engine::kRecurrent;
  int chunk_size = 64;
  int v_block = 64;  // dv columns owned by one CTA (chunked engine)
  // Split engine only: chunks whose prepare output is live in the workspace at once. The
  // sequence is walked in passes of this many chunks so the workspace stays bounded.
  int chunks_per_pass = 0;
  // Recurrent engine only: one warp per v-column with lanes spanning K, instead of one CTA
  // per v-head with the state in shared memory.
  bool warp_specialized = false;
  // Compact state updates are requested per row by a device capture_count. The fused pass
  // skips rows with a positive count and a recurrent tail emits their transition factors.
  bool state_update_tail_pass = false;
  // Ragged prefill can share a launch with decode rows. Keep rows below the chunked crossover on
  // the recurrent engine so their arithmetic does not depend on other scheduled requests.
  bool short_row_tail_pass = false;
  size_t smem_bytes = 0;          // chunked / split-scan kernel
  size_t smem_bytes_prepare = 0;  // split-prepare kernel
  size_t workspace_bytes = 0;
  bool supported = false;
  const char* reject_reason = nullptr;
};

// Whether the register-resident BF16 split kernels (gated_delta_net_reg16_impl.cuh) implement this descriptor. The
// launcher additionally needs an aligned workspace and an SM80+ kernel image, and otherwise runs the generic split.
inline bool Reg16SplitSupports(const Descriptor& desc) {
  return desc.io_type == IoType::kBFloat16 && desc.bf16_precision == Bf16Precision::kBf16 &&
         desc.update_rule == UpdateRule::kGatedDelta && !desc.decay_per_key_dim &&
         desc.head_size_qk == 128 && desc.head_size_v == 128 &&
         desc.num_heads_q == desc.num_heads_k && desc.num_heads_k > 0 && desc.num_heads_v > 0 &&
         desc.num_heads_v % desc.num_heads_k == 0 && desc.num_heads_v / desc.num_heads_k <= 4 &&
         desc.sm_major >= 8;
}

// The analog of cudnn's heuristic mode A. Pure arithmetic on the descriptor and the
// device limits, so it is defined here: tests can then exercise the architecture-dependent
// choices -- notably the consumer-Blackwell shared-memory budget -- without linking the
// provider module or owning that hardware.
inline size_t RecurrentSmemBytes(int dk, int dv) {
  const int reduction_scratch = dv > 2 ? dv : 2;
  return sizeof(float) *
         (static_cast<size_t>(dk) * dv + 2 * dk + reduction_scratch + dk);
}

// The warp kernel keeps its slice of the state in registers, so it only needs a head size
// that divides evenly into 32-lane strips.
inline bool RecurrentIsWarpSpecialized(int dk) {
  return dk == 64 || dk == 128 || dk == 256;
}

// Windowed recurrent engine (long rows of 128-wide key heads with a scalar decay, e.g. prefill of 64-wide gated
// DeltaProduct value heads, which the chunked engines leave to the recurrence): a token-parallel pass writes, per
// window of kWindowedRows rows and v-head, the gates and the key/query products a window's recurrence needs to a
// record in the workspace; the scan then applies a window with one fused reduction of the state.
inline constexpr int kWindowedRows = 3;
inline constexpr int kWindowedRecordFloats = 24;  // 4 * kWindowedRows + kWindowedRows^2 = 21, padded to 16 bytes
inline constexpr int64_t kWindowedMinRows = 64;

inline bool WindowedRecurrentShapeOk(const Descriptor& desc) {
  const int64_t batch = desc.batch > 1 ? desc.batch : 1;
  return desc.head_size_qk == 128 && desc.head_size_v % 16 == 0 && !desc.tree_verify && !desc.decay_per_key_dim &&
         desc.total_tokens / batch >= kWindowedMinRows;
}

// Windows start every kWindowedRows rows of a sequence; record (b, w) of a window starting at row r is
// r / kWindowedRows + b, which is unique and below total_tokens / kWindowedRows + batch.
inline size_t WindowedRecordBytes(const Descriptor& desc) {
  const int64_t batch = desc.batch > 1 ? desc.batch : 1;
  return sizeof(float) * kWindowedRecordFloats * static_cast<size_t>(desc.num_heads_v) *
         static_cast<size_t>(desc.total_tokens / kWindowedRows + batch + 1);
}

inline size_t ChunkedSmemBytes(int bt, int dk, int dvb) {
  const int ld_kh = dk + 8;
  const int ld_vh = dvb + 8;
  const int ld_mh = bt + 8;
  const int ld_vf = (dvb > bt ? dvb : bt) + 4;
  const size_t f = sizeof(float) * static_cast<size_t>(dk * ld_vf + bt * ld_vf + 2 * bt);
  const size_t h = sizeof(uint16_t) * static_cast<size_t>(2 * bt * ld_kh + 2 * bt * ld_vh +
                                                          4 * bt * ld_mh + dk * ld_vh);
  return f + h;
}

// Split engine. K1 holds q, k, the full-width v, and the [BT x BT] matrices of the inverse;
// it never sees the state. The Neumann iterate shares M's tile, so three, not four.
inline size_t SplitPrepareSmemBytes(int bt, int dk, int dv) {
  const int ld_kh = dk + 8;
  const int ld_vh = dv + 8;
  const int ld_mh = bt + 8;
  const int ld_f1 = (dv > bt ? dv : bt) + 4;
  const size_t f = sizeof(float) * static_cast<size_t>(bt * ld_f1 + 2 * bt);
  const size_t h =
      sizeof(uint16_t) * static_cast<size_t>(2 * bt * ld_kh + bt * ld_vh + 3 * bt * ld_mh);
  return f + h;
}

// K2 holds the fp32 state and its 16-bit mma tile, W/Qg (whose upper half is reused for Kd),
// its own v-block of U, P, and one fp32 scratch that covers the [2 BT x DVB] stacked GEMM.
inline size_t SplitScanSmemBytes(int bt, int dk, int dvb) {
  const int ld_kh = dk + 8;
  const int ld_bh = dvb + 8;
  const int ld_mh = bt + 8;
  const int ld_sf = dvb + 4;
  const int ld_f2 = (dvb > bt ? dvb : bt) + 4;
  const size_t f = sizeof(float) * static_cast<size_t>(dk) * (ld_sf + ld_f2);
  const size_t h = sizeof(uint16_t) * static_cast<size_t>(dk * ld_bh + 2 * bt * ld_kh +
                                                          bt * ld_bh + bt * ld_mh);
  return f + h;
}

// Workspace one (head, chunk) needs to hand K1's output to K2: W, Qg, Kd [BT x DK] and
// P [BT x BT] in 16-bit, Uv [BT x DV] in fp32, plus the chunk's scalar decay.
inline size_t SplitTileBytes(int bt, int dk, int dv) {
  return sizeof(uint16_t) * static_cast<size_t>(bt) * (3 * dk + bt) +
         sizeof(float) * (static_cast<size_t>(bt) * dv + 1);
}

// KDA (per-key-dimension decay, BT=16) split engine shared-memory and workspace sizes.
inline size_t KdaSplitPrepareSmemBytes(int bt, int dk, int dv) {
  (void)dv;
  const int ld_kh = dk + 8;
  const size_t f = sizeof(float) * static_cast<size_t>(bt * ld_kh + 2 * bt * bt + bt);
  const size_t h = sizeof(uint16_t) * static_cast<size_t>(2 * bt * ld_kh);
  return f + h;
}

inline size_t KdaSplitScanSmemBytes(int bt, int dk, int dvb) {
  const int ld_kh = dk + 8;
  const int ld_bh = dvb + 8;
  const int ld_mh = bt + 8;
  const int ld_sf = dvb + 4;
  const int ld_f2 = (dvb > bt ? dvb : bt) + 4;
  const size_t f = sizeof(float) * (static_cast<size_t>(dk) * ld_sf +
                                    static_cast<size_t>(2 * bt) * ld_f2 + dk);
  const size_t h = sizeof(uint16_t) * (static_cast<size_t>(dk) * ld_bh +
                                       static_cast<size_t>(2 * bt) * ld_kh +
                                       static_cast<size_t>(bt) * ld_bh +
                                       static_cast<size_t>(bt) * ld_mh);
  return f + h;
}

// One loss bound plus padding keeps the following workspace arrays 16-byte aligned.
inline constexpr int kKdaSplitGuardMetadataFloats = 4;

inline size_t KdaSplitTileBytes(int bt, int dk, int dv) {
  return sizeof(uint16_t) * static_cast<size_t>(bt) * (3 * dk + bt) +
         sizeof(float) * (static_cast<size_t>(bt) * dv + dk + kKdaSplitGuardMetadataFloats);
}

inline Plan SelectPlan(const Descriptor& desc, size_t smem_per_block_optin) {
  Plan plan;
  plan.chunk_size = desc.chunk_size > 0 ? desc.chunk_size : 64;

  const int64_t batch = desc.batch > 1 ? desc.batch : 1;

  const bool wants_state_update_tail_pass =
      desc.state_update_capacity > 0 && desc.state_update_active;
  const bool wants_short_row_tail_pass = desc.ragged;

  // Below the crossover the chunked engine still pays for a full chunk, so a handful of
  // tokens costs the same as 64. Measured crossover on H200 at the Qwen3.8 geometry is
  // ~30 tokens (chunked 46.5 us at T=1 against 17.9 us for a sequential recurrence).
  const bool long_enough = !desc.tree_verify && desc.total_tokens >= kChunkedMinTokens * batch;

  // The fused chunked engine is generic in the value width (it tiles V by v_block), so it can also run
  // head_size_v == 64, but only on request: for a 64-wide value head (e.g. gated DeltaProduct rows) its 16-bit
  // mma operands drift measurably further from an FP32 recurrence than the recurrent engine does. The split
  // engines and their tail kernels are written for 128 x 128 heads.
  const bool value_width_ok =
      desc.head_size_v == 128 || (desc.head_size_v == 64 && desc.preferred_engine == Engine::kChunked);
  const bool shape_ok = desc.head_size_qk == 128 && value_width_ok &&
                        desc.num_heads_q == desc.num_heads_k && desc.num_heads_q > 0 &&
                        desc.num_heads_v % desc.num_heads_q == 0;
  const bool split_shape_ok = shape_ok && desc.head_size_v == 128;

  // Its GEMM operands are 16-bit mma fragments (fp16 or bf16), so float input would be
  // silently narrowed; float stays on the scalar engine.
  const bool type_ok = desc.io_type == IoType::kFloat16 || desc.io_type == IoType::kBFloat16;

  if (long_enough && split_shape_ok && desc.decay_per_key_dim && type_ok && desc.sm_major >= 8 &&
      desc.preferred_engine != Engine::kChunked) {
    constexpr int bt = 16;
    const size_t prep = KdaSplitPrepareSmemBytes(bt, desc.head_size_qk, desc.head_size_v);
    const int narrow = 16;
    const size_t scan_narrow = KdaSplitScanSmemBytes(bt, desc.head_size_qk, narrow);
    const int dvb = (2 * scan_narrow <= smem_per_block_optin) ? narrow : 32;
    const size_t scan = KdaSplitScanSmemBytes(bt, desc.head_size_qk, dvb);
    if (prep <= smem_per_block_optin && scan <= smem_per_block_optin) {
      plan.engine = Engine::kChunkedSplit;
      plan.chunk_size = bt;
      plan.v_block = dvb;
      plan.smem_bytes = scan;
      plan.smem_bytes_prepare = prep;
      plan.state_update_tail_pass = wants_state_update_tail_pass;
      plan.short_row_tail_pass = wants_short_row_tail_pass;
      const size_t tile = KdaSplitTileBytes(bt, desc.head_size_qk, desc.head_size_v);
      const size_t per_chunk = tile * static_cast<size_t>(batch) * desc.num_heads_v;
      const size_t carry_bytes = sizeof(float) * static_cast<size_t>(batch) *
                                 desc.num_heads_v * desc.head_size_v * desc.head_size_qk;
      const int64_t longest = desc.ragged ? desc.total_tokens : (desc.total_tokens + batch - 1) / batch;
      const int total_chunks = static_cast<int>((longest + bt - 1) / bt);
      const size_t kWorkspaceCap = 64u << 20;
      const bool needs_multi_pass =
          per_chunk > 0 && static_cast<size_t>(total_chunks) * per_chunk > kWorkspaceCap;
      const size_t tile_budget =
          (needs_multi_pass && kWorkspaceCap > carry_bytes) ? (kWorkspaceCap - carry_bytes)
                                                            : kWorkspaceCap;
      int per_pass = static_cast<int>(tile_budget / (per_chunk > 0 ? per_chunk : 1));
      per_pass = per_pass < 1 ? 1 : per_pass;
      per_pass = per_pass > total_chunks ? total_chunks : per_pass;
      plan.chunks_per_pass = per_pass;
      plan.workspace_bytes = per_chunk * static_cast<size_t>(per_pass);
      if (per_pass < total_chunks) {
        plan.workspace_bytes += carry_bytes;
      }
      plan.supported = true;
      return plan;
    }
    plan.reject_reason = "KDA split engine exceeds the device shared-memory opt-in limit";
  }

  // The fused chunked engine folds the decay into [BT x BT] gram matrices, which assumes one
  // scalar decay per (token, v-head). Per-key-dim decay (KDA) uses the BT=16 split engine above.
  const bool rule_ok = !desc.decay_per_key_dim;

  if (long_enough && shape_ok && rule_ok && type_ok && desc.sm_major >= 8) {
    plan.v_block = 64;

    // The split engine hoists state-independent chunk preparation out of the serial scan.
    // On discrete consumer Blackwell (SM120, 99 KB opt-in smem, 170 SMs, high GDDR7 bandwidth),
    // BT=32 fits both K1 (50.9 KB) and K2 with dvb=32 (69.7 KB), saturating all SMs during prepare
    // and cutting the scan's per-chunk serial dependency chain by >2x for long small-batch prefills.
    // Keep SM121 (integrated LPDDR5X) on the fused SMEM chunked path to avoid workspace traffic.
    // Ada (SM 8.9, 99 KB opt-in smem, 128 SMs) fits the same tiles and gains the same prepare parallelism.
    // Hopper (SM 9.x, 227 KB opt-in smem) fits the fused BT=64 tiles, which the generic split does not beat once its
    // scan puts two CTAs on an SM (batch x heads > 32). Only the BF16 Reg16 split kernels win over the whole range.
    const int64_t longest_seq = (desc.total_tokens + batch - 1) / batch;
    const bool is_sm120_discrete =
        (desc.sm_major == 12 && desc.sm_minor == 0) || (desc.sm_major == 8 && desc.sm_minor == 9);
    const bool split_is_faster = is_sm120_discrete || (desc.sm_major == 9 && Reg16SplitSupports(desc));
    const bool auto_split = desc.preferred_engine == Engine::kAuto &&
                            split_is_faster &&
                            longest_seq >= 1024 &&
                            batch * desc.num_heads_v <= 64;
    const bool want_split =
        split_shape_ok && (desc.preferred_engine == Engine::kChunkedSplit || auto_split);
    if (want_split) {
      const int bt_candidates[2] = {64, 32};
      for (int bt : bt_candidates) {
        if (desc.chunk_size == 32 && bt != 32) continue;
        const size_t prep = SplitPrepareSmemBytes(bt, desc.head_size_qk, desc.head_size_v);
        const int narrow = 32;
        const size_t scan_narrow = SplitScanSmemBytes(bt, desc.head_size_qk, narrow);
        const int dvb = (2 * scan_narrow <= smem_per_block_optin ||
                         (bt == 32 && is_sm120_discrete && batch * desc.num_heads_v * 2 <= 96))
                            ? narrow
                            : 64;
        const size_t scan = SplitScanSmemBytes(bt, desc.head_size_qk, dvb);
        if (prep <= smem_per_block_optin && scan <= smem_per_block_optin) {
          plan.engine = Engine::kChunkedSplit;
          plan.chunk_size = bt;
          plan.v_block = dvb;
          plan.smem_bytes = scan;
          plan.smem_bytes_prepare = prep;
          plan.state_update_tail_pass = wants_state_update_tail_pass;
          plan.short_row_tail_pass = wants_short_row_tail_pass;
          const size_t tile = SplitTileBytes(bt, desc.head_size_qk, desc.head_size_v);
          const size_t per_chunk = tile * static_cast<size_t>(batch) * desc.num_heads_v;
          const size_t carry_bytes = sizeof(float) * static_cast<size_t>(batch) *
                                     desc.num_heads_v * desc.head_size_v * desc.head_size_qk;
          // Ragged rows can be longer than the average; size by total_tokens (an upper bound on
          // the longest row) so no tail chunk is skipped. Must match LaunchGatedDeltaNetSplitBT.
          const int64_t longest = desc.ragged ? desc.total_tokens : longest_seq;
          const int total_chunks = static_cast<int>((longest + bt - 1) / bt);
          const size_t kWorkspaceCap = 64u << 20;
          const bool needs_multi_pass =
              per_chunk > 0 && static_cast<size_t>(total_chunks) * per_chunk > kWorkspaceCap;
          const size_t tile_budget =
              (needs_multi_pass && kWorkspaceCap > carry_bytes) ? (kWorkspaceCap - carry_bytes)
                                                                : kWorkspaceCap;
          int per_pass = static_cast<int>(tile_budget / (per_chunk > 0 ? per_chunk : 1));
          per_pass = per_pass < 1 ? 1 : per_pass;
          per_pass = per_pass > total_chunks ? total_chunks : per_pass;
          plan.chunks_per_pass = per_pass;
          plan.workspace_bytes = per_chunk * static_cast<size_t>(per_pass);
          if (per_pass < total_chunks) {
            plan.workspace_bytes += carry_bytes;
          }
          plan.supported = true;
          return plan;
        }
      }
      plan.reject_reason = "split engine exceeds the device shared-memory opt-in limit";
      plan.v_block = 64;  // fall through to the fused engine
    }

    // BT=64 is the fastest configuration measured on SM90 but needs 157 KB of shared
    // memory. Consumer Blackwell (SM120) allows only 99 KB per block, where BT=32 fits in
    // 96 KB for about a 10% cost. Take the widest chunk the device can actually hold; an
    // explicit chunk_size of 32 pins the narrow one so that path is reachable on SM90.
    // On high-SM-count devices with small batch*heads (e.g., batch=1, hv=32 on 170-SM SM120),
    // narrowing v_block from 64 to 32 doubles the CTA count (64 -> 128 CTAs) while shrinking
    // shared memory from 88.7 KB to 66.3 KB.
    const bool pin_narrow = desc.chunk_size == 32;
    const int candidates[2] = {64, 32};
    for (int candidate_bt : candidates) {
      if (pin_narrow && candidate_bt != 32) continue;
      int candidate_dvb = plan.v_block;
      if (candidate_bt == 32 && is_sm120_discrete &&
          batch * desc.num_heads_v * 2 <= 96 && desc.head_size_v % 32 == 0) {
        candidate_dvb = 32;
      }
      const size_t bytes = ChunkedSmemBytes(candidate_bt, desc.head_size_qk, candidate_dvb);
      if (bytes <= smem_per_block_optin) {
        plan.chunk_size = candidate_bt;
        plan.v_block = candidate_dvb;
        plan.smem_bytes = bytes;
        plan.engine = Engine::kChunked;
        plan.workspace_bytes = 0;  // the state never leaves shared memory
        plan.state_update_tail_pass = wants_state_update_tail_pass;
        plan.short_row_tail_pass = wants_short_row_tail_pass;
        plan.supported = true;
        return plan;
      }
    }
    plan.reject_reason = "chunked engine exceeds the device shared-memory opt-in limit";
  }

  plan.engine = Engine::kRecurrent;
  plan.smem_bytes = 0;
  plan.workspace_bytes = 0;
  plan.supported = true;
  plan.warp_specialized = RecurrentIsWarpSpecialized(desc.head_size_qk);
  if (plan.warp_specialized && WindowedRecurrentShapeOk(desc)) {
    plan.workspace_bytes = WindowedRecordBytes(desc);
  }
  if (plan.reject_reason == nullptr) {
    if (!long_enough) {
      plan.reject_reason = "below the chunked-engine token threshold";
    } else if (!shape_ok) {
      plan.reject_reason = "unsupported head geometry";
    } else if (!rule_ok) {
      plan.reject_reason = "per-key-dimension decay";
    } else if (!type_ok) {
      plan.reject_reason = "chunked engine requires float16 or bfloat16 input";
    }
  }
  return plan;
}

}  // namespace gated_delta_net
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
