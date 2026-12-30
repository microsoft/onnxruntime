// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// GatedDeltaNet CUDA kernels.
//
// Two engines, chosen by gated_delta_net_plan.h:
//
//  * chunked  -- tensor-core chunked scan for prefill. One CTA owns one
//                (sequence, v-head, v-block) and walks the sequence in BT=64 token chunks,
//                keeping the recurrent state in shared memory for the whole walk. One
//                launch, no per-chunk state materialization.
//  * recurrent -- scalar per-token recurrence for decode / MTP verify, and the only engine
//                that can emit compact per-token transition factors.
//
// Recurrence (gated_delta), per v-head, with S the [K x V] state:
//     S_t = exp(g_t) S_{t-1} + k_t (beta_t (v_t - exp(g_t) S_{t-1}^T k_t))^T
//     o_t = scale * S_t^T q_t
//
// Chunked form over a chunk of BT tokens with gc the within-chunk cumulative log-decay:
//     M[t,s]  = beta_t (k_t . k_s) exp(gc_t - gc_s)             strictly lower
//     U       = (I + M)^-1 (Ubar - Wbar S0),  Ubar = beta v,  Wbar[t] = beta_t exp(gc_t) k_t
//     P[t,s]  = (q_t . k_s) exp(gc_t - gc_s)                    inclusive lower
//     o       = scale (P U + Qg S0),          Qg[t] = q_t exp(gc_t)
//     S1      = exp(gc_BT) S0 + Kd^T U,       Kd[t] = k_t exp(gc_BT - gc_t)
//
// Two properties of that form matter for speed and are relied on below:
//
//  1. W is only ever used as `W S0`, and W = (I+M)^-1 Wbar, so
//     U = (I+M)^-1 Ubar - W S0 = (I+M)^-1 (Ubar - Wbar S0). The 64x128 triangular solve
//     disappears, and since Wbar is only a row scaling of k, Wbar is never materialized
//     either -- the scaling folds into the epilogue of (k S0).
//  2. (I+M)^-1 has an exact closed form. With Dinv the block diagonal of the four 16x16
//     inverses and N = Dinv M (its own 16x16 diagonal blocks are exactly zero), N is
//     strictly block lower over four block levels so N^4 = 0 and
//     (I+M)^-1 = (I - N + N^2 - N^3) Dinv exactly. Four full 64x64x64 GEMMs replace eight
//     tiny serial ones.
//
// k * exp(-gc) is never formed; the decay ratio is applied to the [BT x BT] gram matrices,
// which keeps the exponent bounded within a chunk.

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "contrib_ops/cuda/bert/gated_delta_net_impl.h"
#include "contrib_ops/cuda/bert/gated_delta_net_mma.cuh"
#include "contrib_ops/cuda/bert/tree_parent_ids_device.cuh"
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cuda_common.h"

// Include env_var_utils.h after cuda_common.h: the latter transitively pulls in provider_api.h,
// which defines SHARED_PROVIDER and suppresses env_var_utils.h's own logging.h include.
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net {

namespace {

constexpr int kDVB = 64;  // v columns owned by one CTA in the chunked engine

// Tensors handed to the kernels may start at any element offset inside an allocation, so the
// 16-byte vector accesses are only legal when the base pointer itself is 16-byte aligned.
__device__ __forceinline__ bool IsAligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

template <typename T>
__device__ __forceinline__ int CaptureCount(const VariantPack<T>& pack, const KernelParams& p,
                                            int b, int seq_len) {
  if (pack.capture_count == nullptr || p.state_update_capacity <= 0) return 0;
  return max(0, min(min(pack.capture_count[b], p.state_update_capacity), seq_len));
}

template <typename T>
__device__ __forceinline__ float* StateUpdateDecay(
    const VariantPack<T>& pack, const KernelParams& p, int b, int t, int hv, int d_k, int d_v) {
  if (pack.state_update == nullptr) return nullptr;
  const int64_t decay_width =
      p.decay_per_key_dim_flag ? static_cast<int64_t>(p.num_heads_v) * d_k : p.num_heads_v;
  const int64_t row_width = static_cast<int64_t>(p.state_update_capacity) *
                            (decay_width + p.num_heads_k * d_k + p.num_heads_v * d_v);
  const int64_t head_offset =
      p.decay_per_key_dim_flag ? (static_cast<int64_t>(t) * p.num_heads_v + hv) * d_k
                               : static_cast<int64_t>(t) * p.num_heads_v + hv;
  return pack.state_update + static_cast<int64_t>(b) * row_width + head_offset;
}

template <typename T>
__device__ __forceinline__ float* StateUpdateKey(
    const VariantPack<T>& pack, const KernelParams& p, int b, int t, int hk, int d_k, int d_v) {
  if (pack.state_update == nullptr) return nullptr;
  const int64_t decay_width =
      p.decay_per_key_dim_flag ? static_cast<int64_t>(p.num_heads_v) * d_k : p.num_heads_v;
  const int64_t row_width = static_cast<int64_t>(p.state_update_capacity) *
                            (decay_width + p.num_heads_k * d_k + p.num_heads_v * d_v);
  const int64_t key_offset = static_cast<int64_t>(p.state_update_capacity) * decay_width;
  return pack.state_update + static_cast<int64_t>(b) * row_width + key_offset +
         (static_cast<int64_t>(t) * p.num_heads_k + hk) * d_k;
}

template <typename T>
__device__ __forceinline__ float* StateUpdateDelta(
    const VariantPack<T>& pack, const KernelParams& p, int b, int t, int hv, int d_k, int d_v) {
  if (pack.state_update == nullptr) return nullptr;
  const int64_t decay_width =
      p.decay_per_key_dim_flag ? static_cast<int64_t>(p.num_heads_v) * d_k : p.num_heads_v;
  const int64_t row_width = static_cast<int64_t>(p.state_update_capacity) *
                            (decay_width + p.num_heads_k * d_k + p.num_heads_v * d_v);
  const int64_t delta_offset = static_cast<int64_t>(p.state_update_capacity) *
                               (decay_width + p.num_heads_k * d_k);
  return pack.state_update + static_cast<int64_t>(b) * row_width + delta_offset +
         (static_cast<int64_t>(t) * p.num_heads_v + hv) * d_v;
}

template <typename T>
__device__ __forceinline__ bool IsRecurrentTailRow(const VariantPack<T>& pack,
                                                   const KernelParams& p, int b, int seq_len) {
  return (p.state_update_tail_pass && CaptureCount(pack, p, b, seq_len) > 0) ||
         (p.short_row_tail_pass && seq_len < kChunkedMinTokens);
}

// In deferred mode a row whose capture covers every token keeps final_state at the state before its tokens.
template <typename T>
__device__ __forceinline__ bool IsDeferredRow(const VariantPack<T>& pack, const KernelParams& p, int b,
                                              int seq_len) {
  if (!pack.defer_state_update || seq_len <= 0 || pack.capture_count == nullptr || p.state_update_capacity <= 0) {
    return false;
  }
  const int capped = max(0, min(pack.capture_count[b], p.state_update_capacity));
  return capped == seq_len;
}

template <typename T>
__device__ __forceinline__ int PendingCount(const VariantPack<T>& pack, const KernelParams& p, int b) {
  if (pack.pending_count == nullptr || pack.pending_state_update == nullptr) return 0;
  return max(0, min(pack.pending_count[b], p.state_update_capacity));
}

// Offsets of transition `t` inside one row of the compact state_update layout (shared by the captured output
// and the pending input).
struct CapsuleOffsets {
  int64_t row_width;
  int64_t decay;  // decay of (t, hv), first of d_k entries when the decay is per key dim
  int64_t key;    // key of (t, hk), d_k entries
  int64_t delta;  // delta of (t, hv), d_v entries
};

__device__ __forceinline__ CapsuleOffsets CapsuleOffsetsFor(const KernelParams& p, int t, int hv, int hk,
                                                            int d_k, int d_v) {
  const int64_t decay_width =
      p.decay_per_key_dim_flag ? static_cast<int64_t>(p.num_heads_v) * d_k : p.num_heads_v;
  CapsuleOffsets o;
  o.row_width = static_cast<int64_t>(p.state_update_capacity) *
                (decay_width + p.num_heads_k * d_k + p.num_heads_v * d_v);
  o.decay = p.decay_per_key_dim_flag ? (static_cast<int64_t>(t) * p.num_heads_v + hv) * d_k
                                     : static_cast<int64_t>(t) * p.num_heads_v + hv;
  o.key = static_cast<int64_t>(p.state_update_capacity) * decay_width +
          (static_cast<int64_t>(t) * p.num_heads_k + hk) * d_k;
  o.delta = static_cast<int64_t>(p.state_update_capacity) * (decay_width + p.num_heads_k * d_k) +
            (static_cast<int64_t>(t) * p.num_heads_v + hv) * d_v;
  return o;
}

// Folds the pending transitions of row b into one state element (value column `col`, key index `k`) with the
// arithmetic of GenAI's replay: s = s * decay; s = fma(key, delta, s).
template <typename T>
__device__ __forceinline__ float ApplyPendingElement(const VariantPack<T>& pack, const KernelParams& p, int b,
                                                     int pending, int hv, int hk, int col, int k, int d_k,
                                                     int d_v, float s) {
  const float* row = pack.pending_state_update +
                     static_cast<int64_t>(b) * CapsuleOffsetsFor(p, 0, hv, hk, d_k, d_v).row_width;
  for (int t = 0; t < pending; ++t) {
    const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, d_k, d_v);
    const float decay = row[o.decay + (p.decay_per_key_dim_flag ? k : 0)];
    s *= decay;
    s = fmaf(row[o.key + k], row[o.delta + col], s);
  }
  return s;
}

// Deferred mode for the engines that do not fold pending transitions themselves: writes
// final_state = initial_state + pending transitions, after which the engine runs from final_state.
template <typename T>
__global__ void GatedDeltaNetApplyPendingKernel(VariantPack<T> pack, KernelParams p, int d_k, int d_v) {
  const int b = blockIdx.x, hv = blockIdx.y;
  const int hk = hv * p.num_heads_k / p.num_heads_v;
  const int pending = PendingCount(pack, p, b);
  const int64_t base = (static_cast<int64_t>(b) * p.num_heads_v + hv) * static_cast<int64_t>(d_v) * d_k;
  for (int idx = blockIdx.z * blockDim.x + threadIdx.x; idx < d_v * d_k; idx += gridDim.z * blockDim.x) {
    const int col = idx / d_k, k = idx - col * d_k;
    float s = pack.initial_state != nullptr ? pack.initial_state[base + idx] : 0.0f;
    s = ApplyPendingElement(pack, p, b, pending, hv, hk, col, k, d_k, d_v, s);
    pack.final_state[base + idx] = s;
  }
}

// Padded leading dimensions. A row stride of DK halves (256 B) makes every mma fragment
// load hit the same shared-memory bank across the 8 rows a warp reads, costing an 8-way
// conflict per load; +8 halves (+4 floats) staggers them.
template <int DK, int BT, int DVB = kDVB>
struct Ld {
  static constexpr int kKh = DK + 8;
  static constexpr int kVh = DVB + 8;
  static constexpr int kMh = BT + 8;
  static constexpr int kVf = (DVB > BT ? DVB : BT) + 4;
};

template <typename T, int DK, int BT, int DVB = kDVB>
struct ChunkedSmem {
  T* k_h;       // [BT][LdKh]  k, scaled in place to Kd late in the chunk
  T* q_h;       // [BT][LdKh]  q, scaled in place to Qg late in the chunk
  T* v_h;       // [BT][LdVh]
  T* u_h;       // [BT][LdVh]  R, then U
  T* m_h;       // [BT][LdMh]  M, then P
  T* s_h;       // [DK][LdVh]  16-bit operand copy of the state
  T* db_h;      // [BT][LdMh]  block-diagonal inverse of (I+M)
  T* nb_h;      // [BT][LdMh]  N = Dinv M with the diagonal blocks zeroed
  T* ti_h;      // [BT][LdMh]  Neumann iterate, finally (I+M)^-1
  float* s_f;   // [DK][LdVf]  fp32 state
  float* t_f;   // [BT][LdVf]  gemm scratch, also used as [BT][BT]
  float* gc;    // [BT]
  float* beta;  // [BT]
};

template <typename T, int DK, int BT, int DVB = kDVB>
__device__ __forceinline__ ChunkedSmem<T, DK, BT, DVB> CarveChunked(char* raw) {
  using L = Ld<DK, BT, DVB>;
  ChunkedSmem<T, DK, BT, DVB> s;
  float* f = reinterpret_cast<float*>(raw);
  s.s_f = f;
  f += DK * L::kVf;
  s.t_f = f;
  f += BT * L::kVf;
  s.gc = f;
  f += BT;
  s.beta = f;
  f += BT;
  T* h = reinterpret_cast<T*>(f);
  s.k_h = h;
  h += BT * L::kKh;
  s.q_h = h;
  h += BT * L::kKh;
  s.u_h = h;
  h += BT * L::kVh;
  s.m_h = h;
  h += BT * L::kMh;
  s.s_h = h;
  h += DK * L::kVh;
  s.ti_h = h;
  h += BT * L::kMh;
  // v_h, db_h, and nb_h are contiguous so that once BuildTriInverse and R complete,
  // their combined region (BT * (kVh + 2 * kMh) * 2 B >= BT * kVf * 4 B) can hold u_f.
  s.v_h = h;
  h += BT * L::kVh;
  s.db_h = h;
  h += BT * L::kMh;
  s.nb_h = h;
  h += BT * L::kMh;
  return s;
}

// Writes the scaled [BT x DVB] fp32 scratch tile to the output tensor. The 16-byte stores need a
// 16-byte aligned output base pointer (the tensor may start mid-allocation), else go element-wise.
template <typename T, int DK, int DV, int BT, int DVB = kDVB>
__device__ __forceinline__ void StoreChunkOutput(
    const VariantPack<T>& pack, const KernelParams& p, const float* t_f, int64_t tok_base,
    int chunk0, int len, int hv, int v0, int64_t v_stride, int tid) {
  using L = Ld<DK, BT, DVB>;
  constexpr bool kVecOut = sizeof(T) == 2 && (DV % 8) == 0 && (DVB % 8) == 0;
  const bool vec_out = kVecOut && IsAligned16(pack.output);
  if constexpr (kVecOut) {
    if (vec_out) {
      for (int vec = tid; vec < BT * (DVB / 8); vec += kChunkedThreads) {
        const int t = vec / (DVB / 8), c = (vec % (DVB / 8)) * 8;
        if (t < len) {
          const int64_t tok = tok_base + chunk0 + t;
          const float* tf_row = t_f + t * L::kVf + c;
          uint4 out4;
          out4.x = PackHalf2(FloatToElem<T>(p.scale * tf_row[0]), FloatToElem<T>(p.scale * tf_row[1]));
          out4.y = PackHalf2(FloatToElem<T>(p.scale * tf_row[2]), FloatToElem<T>(p.scale * tf_row[3]));
          out4.z = PackHalf2(FloatToElem<T>(p.scale * tf_row[4]), FloatToElem<T>(p.scale * tf_row[5]));
          out4.w = PackHalf2(FloatToElem<T>(p.scale * tf_row[6]), FloatToElem<T>(p.scale * tf_row[7]));
          *reinterpret_cast<uint4*>(pack.output + tok * v_stride + hv * DV + v0 + c) = out4;
        }
      }
    }
  }
  if (!vec_out) {
    for (int idx = tid; idx < BT * DVB; idx += kChunkedThreads) {
      const int t = idx / DVB, c = idx % DVB;
      if (t < len) {
        const int64_t tok = tok_base + chunk0 + t;
        pack.output[tok * v_stride + hv * DV + v0 + c] = FloatToElem<T>(p.scale * t_f[t * L::kVf + c]);
      }
    }
  }
}

template <typename T, typename MT, bool kExactFp32StateAndU, int DK, int DV, int BT, int DVB = kDVB>
__device__ __forceinline__ void RunChunkedStep(
    char* smem_raw, const VariantPack<T>& pack, const KernelParams& p, int64_t tok_base,
    int chunk0, int len, int hv, int v0, int64_t v_stride, bool needs_retrieval, int tid,
    int warp_id, int lane) {
  using L = Ld<DK, BT, DVB>;
  const ChunkedSmem<MT, DK, BT, DVB> s = CarveChunked<MT, DK, BT, DVB>(smem_raw);
  T* k_in = reinterpret_cast<T*>(s.k_h);
  T* q_in = reinterpret_cast<T*>(s.q_h);
  T* v_in = reinterpret_cast<T*>(s.v_h);

  if constexpr (!kExactFp32StateAndU) {
    for (int pair_idx = tid; pair_idx < (DK * DVB) / 2; pair_idx += kChunkedThreads) {
      const int r = pair_idx / (DVB / 2);
      const int c = (pair_idx % (DVB / 2)) * 2;
      const float2 sf2 = *reinterpret_cast<const float2*>(s.s_f + r * L::kVf + c);
      *reinterpret_cast<uint32_t*>(s.s_h + r * L::kVh + c) =
          PackHalf2(FloatToElem<MT>(sf2.x), FloatToElem<MT>(sf2.y));
    }
  }
  if constexpr (!std::is_same_v<T, MT>) {
    for (int idx = tid; idx < BT * DVB; idx += kChunkedThreads) {
      const int t = idx / DVB, d = idx % DVB;
      s.v_h[t * L::kVh + d] = FloatToElem<MT>(ElemToFloat(v_in[t * L::kVh + d]));
    }
    if (!p.qk_l2_norm) {
      for (int idx = tid; idx < BT * DK; idx += kChunkedThreads) {
        const int t = idx / DK, d = idx % DK;
        s.k_h[t * L::kKh + d] = FloatToElem<MT>(ElemToFloat(k_in[t * L::kKh + d]));
        s.q_h[t * L::kKh + d] = FloatToElem<MT>(ElemToFloat(q_in[t * L::kKh + d]));
      }
    }
  }

  if (p.qk_l2_norm) {
    // One warp per token row; DK=128 so each lane holds four elements.
    for (int t = warp_id; t < BT; t += kChunkedWarps) {
      float qv_reg[DK / 32];
      float kv_reg[DK / 32];
      float sq = 0.0f, sk = 0.0f;
#pragma unroll
      for (int i = 0; i < DK / 32; ++i) {
        const int d = lane + i * 32;
        const float qv = ElemToFloat(q_in[t * L::kKh + d]);
        const float kv = ElemToFloat(k_in[t * L::kKh + d]);
        qv_reg[i] = qv;
        kv_reg[i] = kv;
        sq += qv * qv;
        sk += kv * kv;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, off);
        sk += __shfl_xor_sync(0xffffffff, sk, off);
      }
      const float l2_eps = (p.gate_activation == GateActivation::kSigmoidDecay) ? 1e-6f : 1e-12f;
      const float rq = rsqrtf(sq + l2_eps), rk = rsqrtf(sk + l2_eps);
#pragma unroll
      for (int i = 0; i < DK / 32; ++i) {
        const int d = lane + i * 32;
        s.q_h[t * L::kKh + d] = FloatToElem<MT>(qv_reg[i] * rq);
        s.k_h[t * L::kKh + d] = FloatToElem<MT>(kv_reg[i] * rk);
      }
    }
  }

  InclusiveScanBT<BT>(s.gc, tid);
  __syncthreads();
  const float g_total = s.gc[BT - 1];

  SmemGemm<BT, BT, DK, false, true, false>(s.t_f, L::kVf, s.k_h, L::kKh, s.k_h, L::kKh, warp_id,
                                           lane);
  __syncthreads();
  for (int idx = tid; idx < BT * BT; idx += kChunkedThreads) {
    const int t = idx / BT, sc = idx % BT;
    const float m = (sc < t && needs_retrieval)
                        ? s.beta[t] * s.t_f[t * L::kVf + sc] * __expf(s.gc[t] - s.gc[sc])
                        : 0.0f;
    s.m_h[t * L::kMh + sc] = FloatToElem<MT>(m);
  }
  __syncthreads();

  BuildTriInverse<BT>(s.m_h, L::kMh, s.db_h, s.nb_h, s.ti_h, L::kMh, s.t_f, L::kVf, warp_id,
                      lane, tid);

  if constexpr (kExactFp32StateAndU) {
    if constexpr (std::is_same_v<MT, __nv_bfloat16>) {
      SmemGemm<BT, BT, DK, false, true, false>(s.t_f, L::kVf, s.q_h, L::kKh, s.k_h, L::kKh, warp_id,
                                               lane);
      __syncthreads();
      for (int idx = tid; idx < BT * BT; idx += kChunkedThreads) {
        const int t = idx / BT, sc = idx % BT;
        s.m_h[t * L::kMh + sc] = FloatToElem<MT>(
            (sc <= t && t < len) ? s.t_f[t * L::kVf + sc] * __expf(s.gc[t] - s.gc[sc]) : 0.0f);
      }
      for (int pair_idx = tid; pair_idx < (BT * DK) / 2; pair_idx += kChunkedThreads) {
        const int t = pair_idx / (DK / 2), d = (pair_idx % (DK / 2)) * 2;
        const float sq = __expf(s.gc[t]);
        const uint32_t qh2 = *reinterpret_cast<const uint32_t*>(s.q_h + t * L::kKh + d);
        const MT* qh_e = reinterpret_cast<const MT*>(&qh2);
        *reinterpret_cast<uint32_t*>(s.q_h + t * L::kKh + d) =
            PackHalf2(ScaleElem(qh_e[0], sq), ScaleElem(qh_e[1], sq));
      }
      __syncthreads();

      float* r_f = reinterpret_cast<float*>(s.v_h);
      SmemGemmFp32StateDualS0Bf16<BT, DVB, DK>(
          r_f, L::kVf, s.t_f, L::kVf, s.k_h, L::kKh, s.q_h, L::kKh,
          s.s_f, L::kVf, s.s_h, L::kVh, s.v_h, L::kVh, s.gc, s.beta,
          needs_retrieval, warp_id, lane, tid);
      __syncthreads();

      const float decay_all = __expf(g_total);
      for (int pair_idx = tid; pair_idx < (BT * DK) / 2; pair_idx += kChunkedThreads) {
        const int t = pair_idx / (DK / 2), d = (pair_idx % (DK / 2)) * 2;
        const float sk = __expf(g_total - s.gc[t]);
        const uint32_t kh2 = *reinterpret_cast<const uint32_t*>(s.k_h + t * L::kKh + d);
        const MT* kh_e = reinterpret_cast<const MT*>(&kh2);
        *reinterpret_cast<uint32_t*>(s.k_h + t * L::kKh + d) =
            PackHalf2(ScaleElem(kh_e[0], sk), ScaleElem(kh_e[1], sk));
      }
      for (int pair_idx = tid; pair_idx < (DK * DVB) / 2; pair_idx += kChunkedThreads) {
        const int r = pair_idx / (DVB / 2), c = (pair_idx % (DVB / 2)) * 2;
        const float2 sf2 = *reinterpret_cast<const float2*>(s.s_f + r * L::kVf + c);
        *reinterpret_cast<float2*>(s.s_f + r * L::kVf + c) =
            make_float2(sf2.x * decay_all, sf2.y * decay_all);
      }
      __syncthreads();

      float* u_f = reinterpret_cast<float*>(s.s_h);
      SmemGemmFp32State<BT, DVB, BT, false>(u_f, L::kVf, s.ti_h, L::kMh, r_f, L::kVf, s.u_h,
                                            L::kVh, warp_id, lane, tid);
      __syncthreads();

      SmemGemmFp32StateDualUBf16<BT, DK, DVB>(
          s.t_f, L::kVf, s.s_f, L::kVf, s.m_h, L::kMh, s.k_h, L::kKh,
          u_f, L::kVf, s.u_h, L::kVh, warp_id, lane, tid);
      __syncthreads();
      StoreChunkOutput<T, DK, DV, BT, DVB>(pack, p, s.t_f, tok_base, chunk0, len, hv, v0, v_stride, tid);
      __syncthreads();
    } else {
      SmemGemmFp32State<BT, DVB, DK, false>(s.t_f, L::kVf, s.k_h, L::kKh, s.s_f, L::kVf, s.s_h,
                                            L::kVh, warp_id, lane, tid);
      __syncthreads();
      for (int idx = tid; idx < BT * DVB; idx += kChunkedThreads) {
        const int t = idx / DVB, c = idx % DVB;
        const float vv = ElemToFloat(s.v_h[t * L::kVh + c]);
        const float r = needs_retrieval ? vv - __expf(s.gc[t]) * s.t_f[t * L::kVf + c] : vv;
        s.t_f[t * L::kVf + c] = s.beta[t] * r;
      }
      __syncthreads();
      float* u_f = reinterpret_cast<float*>(s.v_h);
      SmemGemmFp32State<BT, DVB, BT, false>(u_f, L::kVf, s.ti_h, L::kMh, s.t_f, L::kVf, s.u_h,
                                            L::kVh, warp_id, lane, tid);
      __syncthreads();

      SmemGemm<BT, BT, DK, false, true, false>(s.t_f, L::kVf, s.q_h, L::kKh, s.k_h, L::kKh, warp_id,
                                               lane);
      __syncthreads();
      for (int idx = tid; idx < BT * BT; idx += kChunkedThreads) {
        const int t = idx / BT, sc = idx % BT;
        s.m_h[t * L::kMh + sc] = FloatToElem<MT>(
            (sc <= t && t < len) ? s.t_f[t * L::kVf + sc] * __expf(s.gc[t] - s.gc[sc]) : 0.0f);
      }
      for (int idx = tid; idx < BT * DK; idx += kChunkedThreads) {
        const int t = idx / DK, d = idx % DK;
        s.k_h[t * L::kKh + d] = ScaleElem(s.k_h[t * L::kKh + d], __expf(g_total - s.gc[t]));
        s.q_h[t * L::kKh + d] = ScaleElem(s.q_h[t * L::kKh + d], __expf(s.gc[t]));
      }
      __syncthreads();

      SmemGemmFp32State<BT, DVB, BT, false>(s.t_f, L::kVf, s.m_h, L::kMh, u_f, L::kVf, s.u_h,
                                            L::kVh, warp_id, lane, tid);
      __syncthreads();
      SmemGemmFp32State<BT, DVB, DK, true>(s.t_f, L::kVf, s.q_h, L::kKh, s.s_f, L::kVf, s.s_h,
                                           L::kVh, warp_id, lane, tid);
      __syncthreads();
      StoreChunkOutput<T, DK, DV, BT, DVB>(pack, p, s.t_f, tok_base, chunk0, len, hv, v0, v_stride, tid);

      const float decay_all = __expf(g_total);
      for (int idx = tid; idx < DK * DVB; idx += kChunkedThreads) {
        s.s_f[(idx / DVB) * L::kVf + idx % DVB] *= decay_all;
      }
      __syncthreads();
      SmemGemmFp32State<DK, DVB, BT, true, kChunkedWarps, MT, /*TA=*/true>(
          s.s_f, L::kVf, s.k_h, L::kKh, u_f, L::kVf, s.u_h, L::kVh, warp_id, lane, tid);
      __syncthreads();
    }
  } else {
    SmemGemm<BT, DVB, DK, false, false, false>(s.t_f, L::kVf, s.k_h, L::kKh, s.s_h, L::kVh,
                                               warp_id, lane);
    __syncthreads();
    for (int pair_idx = tid; pair_idx < (BT * DVB) / 2; pair_idx += kChunkedThreads) {
      const int t = pair_idx / (DVB / 2);
      const int c = (pair_idx % (DVB / 2)) * 2;
      const uint32_t vv2 = *reinterpret_cast<const uint32_t*>(s.v_h + t * L::kVh + c);
      const MT* vv_elems = reinterpret_cast<const MT*>(&vv2);
      const float vv0 = ElemToFloat(vv_elems[0]);
      const float vv1 = ElemToFloat(vv_elems[1]);
      const float2 tf2 = *reinterpret_cast<const float2*>(s.t_f + t * L::kVf + c);
      const float exp_gc = needs_retrieval ? __expf(s.gc[t]) : 0.0f;
      const float beta_t = s.beta[t];
      const float r0 = needs_retrieval ? vv0 - exp_gc * tf2.x : vv0;
      const float r1 = needs_retrieval ? vv1 - exp_gc * tf2.y : vv1;
      *reinterpret_cast<uint32_t*>(s.u_h + t * L::kVh + c) =
          PackHalf2(FloatToElem<MT>(beta_t * r0), FloatToElem<MT>(beta_t * r1));
    }
    __syncthreads();
    SmemGemm<BT, DVB, BT, false, false, false, MT, kChunkedWarps, MT, /*SyncBeforeStore=*/true>(
        s.u_h, L::kVh, s.ti_h, L::kMh, s.u_h, L::kVh, warp_id, lane);
    __syncthreads();

    SmemGemm<BT, BT, DK, false, true, false>(s.t_f, L::kVf, s.q_h, L::kKh, s.k_h, L::kKh, warp_id,
                                             lane);
    __syncthreads();
    for (int idx = tid; idx < BT * BT; idx += kChunkedThreads) {
      const int t = idx / BT, sc = idx % BT;
      s.m_h[t * L::kMh + sc] = FloatToElem<MT>(
          (sc <= t && t < len) ? s.t_f[t * L::kVf + sc] * __expf(s.gc[t] - s.gc[sc]) : 0.0f);
    }
    for (int pair_idx = tid; pair_idx < (BT * DK) / 2; pair_idx += kChunkedThreads) {
      const int t = pair_idx / (DK / 2);
      const int d = (pair_idx % (DK / 2)) * 2;
      const float gc_t = s.gc[t];
      const float sk = __expf(g_total - gc_t);
      const float sq = __expf(gc_t);
      const uint32_t kh2 = *reinterpret_cast<const uint32_t*>(s.k_h + t * L::kKh + d);
      const uint32_t qh2 = *reinterpret_cast<const uint32_t*>(s.q_h + t * L::kKh + d);
      const MT* kh_e = reinterpret_cast<const MT*>(&kh2);
      const MT* qh_e = reinterpret_cast<const MT*>(&qh2);
      *reinterpret_cast<uint32_t*>(s.k_h + t * L::kKh + d) =
          PackHalf2(ScaleElem(kh_e[0], sk), ScaleElem(kh_e[1], sk));
      *reinterpret_cast<uint32_t*>(s.q_h + t * L::kKh + d) =
          PackHalf2(ScaleElem(qh_e[0], sq), ScaleElem(qh_e[1], sq));
    }
    __syncthreads();

    SmemGemm<BT, DVB, BT, false, false, false>(s.t_f, L::kVf, s.m_h, L::kMh, s.u_h, L::kVh,
                                               warp_id, lane);
    __syncthreads();
    SmemGemm<BT, DVB, DK, false, false, true>(s.t_f, L::kVf, s.q_h, L::kKh, s.s_h, L::kVh,
                                              warp_id, lane);
    __syncthreads();
    StoreChunkOutput<T, DK, DV, BT, DVB>(pack, p, s.t_f, tok_base, chunk0, len, hv, v0, v_stride, tid);

    SmemGemm<DK, DVB, BT, true, false, true>(s.s_f, L::kVf, s.k_h, L::kKh, s.u_h, L::kVh,
                                             warp_id, lane, __expf(g_total));
    __syncthreads();
  }
}

template <typename T, int DK, int DV, int BT, int DVB = kDVB>
__device__ __noinline__ void RunChunkedStepExactBf16Fallback(
    char* smem_raw, const VariantPack<T>& pack, const KernelParams& p, int64_t tok_base,
    int chunk0, int len, int hv, int v0, int64_t v_stride, bool needs_retrieval, int tid,
    int warp_id, int lane) {
  RunChunkedStep<T, T, /*kExactFp32StateAndU=*/true, DK, DV, BT, DVB>(
      smem_raw, pack, p, tok_base, chunk0, len, hv, v0, v_stride, needs_retrieval, tid, warp_id,
      lane);
}

// ---------------------------------------------------------------------------
// Chunked engine
// ---------------------------------------------------------------------------
template <typename T, int DK, int DV, int BT, bool InputTypeGates,
          Bf16Precision kBf16Prec = Bf16Precision::kFp32, int DVB = kDVB>
__global__ __launch_bounds__(kChunkedThreads) void GatedDeltaNetChunkedKernel(
    VariantPack<T> pack, KernelParams p) {
  using L = Ld<DK, BT, DVB>;
  // ldmatrix and the uint4/float2 shared-memory accesses need a 16-byte aligned base.
  extern __shared__ __align__(16) char smem_raw[];
  const ChunkedSmem<T, DK, BT, DVB> s = CarveChunked<T, DK, BT, DVB>(smem_raw);

  const int b = blockIdx.x, hv = blockIdx.y, v0 = blockIdx.z * DVB;
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  // Uniform across the CTA: seq_len depends only on blockIdx.x.
  if (IsRecurrentTailRow(pack, p, b, seq_len)) return;

  const int64_t out_stride = static_cast<int64_t>(p.num_heads_v) * DV;
  const int64_t packed_stride =
      static_cast<int64_t>(p.num_heads_q) * DK + static_cast<int64_t>(p.num_heads_k) * DK + out_stride;
  const int64_t q_stride = pack.packed_qkv ? packed_stride : static_cast<int64_t>(p.num_heads_q) * DK;
  const int64_t k_stride = pack.packed_qkv ? packed_stride : static_cast<int64_t>(p.num_heads_k) * DK;
  const int64_t v_stride = pack.packed_qkv ? packed_stride : out_stride;
  const int64_t st_off = (static_cast<int64_t>(b) * p.num_heads_v + hv) * DV * DK;

  const bool needs_decay = pack.decay != nullptr &&
                           (p.update_rule == UpdateRule::kGated ||
                            p.update_rule == UpdateRule::kGatedDelta);
  const bool needs_retrieval =
      p.update_rule == UpdateRule::kDelta || p.update_rule == UpdateRule::kGatedDelta;

  constexpr bool kCheckFp16 =
      std::is_same_v<T, __nv_bfloat16> && kBf16Prec == Bf16Precision::kFp16;
  // The uint4 global loads need 16-byte aligned base pointers and row strides; a valid tensor may start at any
  // 2-byte offset inside an allocation, so fall back to the scalar loads when it does not.
  constexpr bool kVecIo =
      !kCheckFp16 && sizeof(T) == 2 && (DK % 8) == 0 && (DV % 8) == 0 && (DVB % 8) == 0;
  const bool vec_in =
      kVecIo && IsAligned16(pack.key) && IsAligned16(pack.query) && IsAligned16(pack.value) &&
      ((q_stride * sizeof(T)) & 15) == 0;

  for (int idx = tid; idx < DK * DVB; idx += kChunkedThreads) {
    const int r = idx / DVB, c = idx % DVB;
    s.s_f[r * L::kVf + c] =
        pack.initial_state != nullptr
            ? pack.initial_state[st_off + static_cast<int64_t>(v0 + c) * DK + r]
            : 0.0f;
  }
  __syncthreads();

  for (int chunk0 = 0; chunk0 < seq_len; chunk0 += BT) {
    const int len = min(BT, seq_len - chunk0);
    // Safe FP16 range check in registers during the single global->shared load pass:
    // fall back when conservative FP16 operand and intermediate-product bounds are exceeded.
    bool thread_out_of_fp16 = kCheckFp16 && (fabsf(p.scale) > 16.0f);
    if constexpr (kCheckFp16) {
      int thread_s_max = 0, s_flags = 0;
      for (int idx = tid; idx < DK * DVB; idx += kChunkedThreads) {
        const int r = idx / DVB, c = idx % DVB;
        const int abits = __float_as_int(fabsf(s.s_f[r * L::kVf + c]));
        thread_s_max = max(thread_s_max, abits);
        s_flags |= (abits == 0) ? 1 : ((abits < 0x33800000) ? 2 : 0);
      }
      if (thread_s_max > 0x43800000 || (thread_s_max != 0 && thread_s_max < 0x38800000) ||
          (s_flags & 2) != 0) {
        thread_out_of_fp16 = true;
      }
    }
    // Bound ||k||_2 <= 1, not just individual components, so retrieval cannot amplify the inverse.
    const int max_k_bits = p.qk_l2_norm      ? 0x46000000
                           : needs_retrieval ? __float_as_int(1.0f / sqrtf(static_cast<float>(DK)))
                                             : 0x41000000;
    const int max_q_bits = p.qk_l2_norm ? 0x46000000 : 0x41000000;
    int thread_q_max = 0, thread_k_max = 0, thread_v_max = 0;
    if constexpr (kVecIo) {
      if (vec_in) {
        for (int vec = tid; vec < BT * (DK / 8); vec += kChunkedThreads) {
          const int t = vec / (DK / 8), d = (vec % (DK / 8)) * 8;
          const int64_t tok = tok_base + chunk0 + t;
          const uint4 kv4 = (t < len)
                                ? *reinterpret_cast<const uint4*>(pack.key + tok * k_stride + hk * DK + d)
                                : make_uint4(0u, 0u, 0u, 0u);
          const uint4 qv4 = (t < len)
                                ? *reinterpret_cast<const uint4*>(pack.query + tok * q_stride + hq * DK + d)
                                : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(s.k_h + t * L::kKh + d) = kv4;
          *reinterpret_cast<uint4*>(s.q_h + t * L::kKh + d) = qv4;
        }
        for (int vec = tid; vec < BT * (DVB / 8); vec += kChunkedThreads) {
          const int t = vec / (DVB / 8), d = (vec % (DVB / 8)) * 8;
          const int64_t tok = tok_base + chunk0 + t;
          const uint4 vv4 = (t < len)
                                ? *reinterpret_cast<const uint4*>(pack.value + tok * v_stride + hv * DV + v0 + d)
                                : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(s.v_h + t * L::kVh + d) = vv4;
        }
      }
    }
    if (!vec_in) {
      for (int idx = tid; idx < BT * DK; idx += kChunkedThreads) {
        const int t = idx / DK, d = idx % DK;
        const int64_t tok = tok_base + chunk0 + t;
        const T kv = (t < len) ? pack.key[tok * k_stride + hk * DK + d] : FloatToElem<T>(0.f);
        const T qv = (t < len) ? pack.query[tok * q_stride + hq * DK + d] : FloatToElem<T>(0.f);
        s.k_h[t * L::kKh + d] = kv;
        s.q_h[t * L::kKh + d] = qv;
        if constexpr (kCheckFp16) {
          if (t < len) {
            thread_k_max = max(thread_k_max, __float_as_int(fabsf(ElemToFloat(kv))));
            thread_q_max = max(thread_q_max, __float_as_int(fabsf(ElemToFloat(qv))));
          }
        }
      }
      if constexpr (kCheckFp16) {
        if (thread_k_max > max_k_bits || thread_q_max > max_q_bits ||
            (!p.qk_l2_norm && ((thread_k_max != 0 && thread_k_max < 0x38800000) ||
                               (thread_q_max != 0 && thread_q_max < 0x38800000)))) {
          thread_out_of_fp16 = true;
        }
      }
      for (int idx = tid; idx < BT * DVB; idx += kChunkedThreads) {
        const int t = idx / DVB, d = idx % DVB;
        const int64_t tok = tok_base + chunk0 + t;
        const T vv = (t < len) ? pack.value[tok * v_stride + hv * DV + v0 + d] : FloatToElem<T>(0.f);
        s.v_h[t * L::kVh + d] = vv;
        if constexpr (kCheckFp16) {
          if (t < len) {
            thread_v_max = max(thread_v_max, __float_as_int(fabsf(ElemToFloat(vv))));
          }
        }
      }
    }
    if constexpr (kCheckFp16) {
      if (thread_v_max > 0x43800000 || (thread_v_max != 0 && thread_v_max < 0x38800000)) {
        thread_out_of_fp16 = true;
      }
    }
    if (tid < BT) {
      const int64_t tok = tok_base + chunk0 + tid;
      const int64_t gi = tok * p.num_heads_v + hv;
      float g = 0.0f, be = 0.0f;
      if (tid < len) {
        g = needs_decay ? EffectiveDecay(LoadGate<T>(pack.decay, gi, InputTypeGates), pack.a_log, pack.dt_bias, hv,
                                         p.gate_activation, p.gate_lower_bound)
                        : 0.0f;
        be = pack.beta != nullptr ? EffectiveBeta(LoadGate<T>(pack.beta, gi, InputTypeGates), p.beta_activation) : 1.0f;
      }
      s.gc[tid] = g;
      s.beta[tid] = be;
      if constexpr (kCheckFp16) {
        if (tid < len && (!(g <= 0.0f) || !(fabsf(be) <= 1.0f) || (needs_retrieval && be < 0.0f))) {
          thread_out_of_fp16 = true;
        }
      }
    }

    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      if constexpr (kBf16Prec == Bf16Precision::kBf16) {
        __syncthreads();
        RunChunkedStep<T, T, /*kExactFp32StateAndU=*/false, DK, DV, BT, DVB>(
            smem_raw, pack, p, tok_base, chunk0, len, hv, v0, out_stride, needs_retrieval, tid,
            warp_id, lane);
      } else if constexpr (kBf16Prec == Bf16Precision::kFp16) {
        const bool out_of_fp16 = __syncthreads_or(thread_out_of_fp16) != 0;
        if (!out_of_fp16) {
          RunChunkedStep<T, __half, /*kExactFp32StateAndU=*/false, DK, DV, BT, DVB>(
              smem_raw, pack, p, tok_base, chunk0, len, hv, v0, out_stride, needs_retrieval, tid,
              warp_id, lane);
        } else {
          RunChunkedStepExactBf16Fallback<T, DK, DV, BT, DVB>(
              smem_raw, pack, p, tok_base, chunk0, len, hv, v0, out_stride, needs_retrieval, tid,
              warp_id, lane);
        }
      } else {
        __syncthreads();
        RunChunkedStep<T, T, /*kExactFp32StateAndU=*/true, DK, DV, BT, DVB>(
            smem_raw, pack, p, tok_base, chunk0, len, hv, v0, out_stride, needs_retrieval, tid,
            warp_id, lane);
      }
    } else {
      __syncthreads();
      RunChunkedStep<T, T, /*kExactFp32StateAndU=*/false, DK, DV, BT, DVB>(
          smem_raw, pack, p, tok_base, chunk0, len, hv, v0, out_stride, needs_retrieval, tid,
          warp_id, lane);
    }
  }

  if (pack.final_state != nullptr) {
    for (int idx = tid; idx < DK * DVB; idx += kChunkedThreads) {
      const int r = idx / DVB, c = idx % DVB;
      pack.final_state[st_off + static_cast<int64_t>(v0 + c) * DK + r] = s.s_f[r * L::kVf + c];
    }
  }
}

// ---------------------------------------------------------------------------
// Warp-specialised decode engine.
//
// One warp owns one (sequence, v-head, v-column); its lanes span the K axis, so each lane
// keeps DK/32 state elements in registers. Three things fall out of that mapping:
//
//  * The state is V-major [.., V, K], so lanes reading consecutive k are fully coalesced.
//    The generic kernel below walks the same buffer with consecutive threads on v, which
//    strides every access by DK.
//  * Both reductions (S^T k and S^T q) are over K, so they are warp shuffles. The token
//    loop needs no __syncthreads() and no shared memory at all.
//  * The grid is (sequences, v-heads, V/warps) instead of (sequences, v-heads), which at
//    the Qwen3.8 geometry is 768 CTAs against 48.
// ---------------------------------------------------------------------------
template <int DK>
__device__ __forceinline__ float WarpReduceK(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
  return v;
}

template <typename T, int DK, int kWarps, bool InputTypeGates, bool PackedQkv, bool QwenS2 = false>
__global__ __launch_bounds__(32 * kWarps) void GatedDeltaNetDecodeWarpKernel(
    VariantPack<T> pack, KernelParams p, int d_v) {
  if constexpr (QwenS2) {
    // Host dispatch checks every field before replacing it with a compile-time constant.
    p.num_heads_q = p.num_heads_k = 16;
    p.num_heads_v = 48;
    p.gate_activation = GateActivation::kSoftplusDecay;
    p.beta_activation = BetaActivation::kSigmoid;
    p.update_rule = UpdateRule::kGatedDelta;
    p.qk_l2_norm = true;
    p.decay_per_key_dim_flag = 0;
    p.state_update_tail_pass = p.short_row_tail_pass = false;
    d_v = 128;
  }
  constexpr int kRegs = DK / 32;  // state elements per lane
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int b = blockIdx.x, hv = blockIdx.y;
  const int col = blockIdx.z * kWarps + warp;
  if (col >= d_v) return;

  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  if ((p.state_update_tail_pass || p.short_row_tail_pass) &&
      !IsRecurrentTailRow(pack, p, b, seq_len)) {
    return;
  }
  const int capture_count = CaptureCount(pack, p, b, seq_len);

  const int64_t packed_stride = (static_cast<int64_t>(p.num_heads_q) + p.num_heads_k) * DK +
                                static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t q_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_q) * DK;
  const int64_t k_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_k) * DK;
  const int64_t v_stride = static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t v_input_stride = PackedQkv ? packed_stride : v_stride;
  const int64_t st_off =
      (static_cast<int64_t>(b) * p.num_heads_v + hv) * static_cast<int64_t>(d_v) * DK +
      static_cast<int64_t>(col) * DK;

  const bool needs_decay = pack.decay != nullptr && (p.update_rule == UpdateRule::kGated ||
                                                     p.update_rule == UpdateRule::kGatedDelta);
  const bool needs_retrieval =
      p.update_rule == UpdateRule::kDelta || p.update_rule == UpdateRule::kGatedDelta;
  const bool decay_per_key_dim = p.decay_per_key_dim_flag != 0;

  // Read the whole incoming row before writing anything: initial_state and final_state are
  // permitted to be the same allocation. Lane l takes k = l, l+32, ... rather than a
  // contiguous run: each of the kRegs accesses is then its own fully coalesced warp
  // transaction, and the extra requests in flight beat the single wide float4 a contiguous
  // run would allow (measured 5.86 us against 6.37 us at the Qwen3.8 decode shape).
  // Pending transitions are loaded before the state so all of these independent loads are in flight together;
  // folding them one dependent load at a time would serialize several memory round trips per warp.
  constexpr int kFoldRegs = 4;
  const int pending = PendingCount(pack, p, b);
  const float* pending_row =
      pending > 0 ? pack.pending_state_update +
                        static_cast<int64_t>(b) * CapsuleOffsetsFor(p, 0, hv, hk, DK, d_v).row_width
                  : nullptr;
  const bool fast_fold = pending > 0 && pending <= kFoldRegs && !decay_per_key_dim;
  float fold_key[kFoldRegs][kRegs];
  float fold_decay[kFoldRegs];
  float fold_delta[kFoldRegs];
  if (fast_fold) {
#pragma unroll
    for (int t = 0; t < kFoldRegs; ++t) {
      if (t < pending) {
        const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, DK, d_v);
        fold_decay[t] = pending_row[o.decay];
        fold_delta[t] = pending_row[o.delta + col];
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
          fold_key[t][i] = pending_row[o.key + lane + i * 32];
        }
      }
    }
  }

  float s[kRegs];
#pragma unroll
  for (int i = 0; i < kRegs; ++i) {
    const int k = lane + i * 32;
    s[i] = pack.initial_state != nullptr ? pack.initial_state[st_off + k] : 0.0f;
  }

  if (fast_fold) {
#pragma unroll
    for (int t = 0; t < kFoldRegs; ++t) {
      if (t < pending) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
          s[i] *= fold_decay[t];
          s[i] = fmaf(fold_key[t][i], fold_delta[t], s[i]);
        }
      }
    }
  } else if (pending > 0) {
    for (int t = 0; t < pending; ++t) {
      const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, DK, d_v);
      const float delta = pending_row[o.delta + col];
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        const int k = lane + i * 32;
        s[i] *= pending_row[o.decay + (decay_per_key_dim ? k : 0)];
        s[i] = fmaf(pending_row[o.key + k], delta, s[i]);
      }
    }
  }
  const bool deferred_row = IsDeferredRow(pack, p, b, seq_len);
  if (deferred_row && pack.final_state != nullptr) {
    // Each lane rewrites only the elements it already read, so aliasing initial_state is safe.
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      pack.final_state[st_off + lane + i * 32] = s[i];
    }
  }

  // The inputs of token t + 1 do not depend on the recurrence, so they are loaded before token t is computed: their
  // global-memory latency then overlaps token t's dependent shuffle chain instead of stalling every token. Long rows
  // run here whenever the chunked engine cannot serve the head geometry (for example 64-wide value heads in prefill).
  // Only the load order changes; the arithmetic is the same.
  const bool scalar_decay = needs_decay && !decay_per_key_dim;
  float kv_next[kRegs], qv_next[kRegs];
  float gate_next = 0.0f, beta_next = 0.0f, v_next = 0.0f;
  auto load_token = [&](int64_t tok) {
    const int64_t gi = tok * p.num_heads_v + hv;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      const int k = lane + i * 32;
      kv_next[i] = static_cast<float>(pack.key[tok * k_stride + hk * DK + k]);
      qv_next[i] = static_cast<float>(pack.query[tok * q_stride + hq * DK + k]);
    }
    if (scalar_decay) gate_next = LoadGate<T>(pack.decay, gi, InputTypeGates);
    if (pack.beta != nullptr) beta_next = LoadGate<T>(pack.beta, gi, InputTypeGates);
    v_next = static_cast<float>(pack.value[tok * v_input_stride + hv * d_v + col]);
  };
  if (seq_len > 0) load_token(tok_base);

  for (int t = 0; t < seq_len; ++t) {
    const int64_t tok = tok_base + t;

    float kv[kRegs], qv[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      kv[i] = kv_next[i];
      qv[i] = qv_next[i];
    }
    const float gate_raw = gate_next;
    const float beta_raw = beta_next;
    const float vv = v_next;
    if (t + 1 < seq_len) load_token(tok + 1);

    if (p.qk_l2_norm) {
      float nq = 0.0f, nk = 0.0f;
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        nq += qv[i] * qv[i];
        nk += kv[i] * kv[i];
      }
      const float l2_eps = (p.gate_activation == GateActivation::kSigmoidDecay) ? 1e-6f : 1e-12f;
      const float rq = rsqrtf(WarpReduceK<DK>(nq) + l2_eps);
      const float rk = rsqrtf(WarpReduceK<DK>(nk) + l2_eps);
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        qv[i] *= rq;
        kv[i] *= rk;
      }
    }

    float decay_scalar = 1.0f;
    if (scalar_decay) {
      decay_scalar = __expf(EffectiveDecay(gate_raw, pack.a_log, pack.dt_bias, hv,
                                           p.gate_activation, p.gate_lower_bound));
    }
    float g_regs[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      if (needs_decay && decay_per_key_dim) {
        const int k = lane + i * 32;
        const float raw = LoadGate<T>(pack.decay, (tok * p.num_heads_v + hv) * DK + k, InputTypeGates);
        g_regs[i] = __expf(EffectiveDecay(raw, pack.a_log, pack.dt_bias, hv, k, DK,
                                          p.dt_bias_per_key_dim_flag != 0, p.gate_lower_bound,
                                          p.gate_activation));
        s[i] *= g_regs[i];
      } else {
        g_regs[i] = decay_scalar;
        s[i] *= decay_scalar;
      }
    }

    float r = 0.0f;
    if (needs_retrieval) {
#pragma unroll
      for (int i = 0; i < kRegs; ++i) r += s[i] * kv[i];
      r = WarpReduceK<DK>(r);
    }

    const float beta_t = pack.beta != nullptr ? EffectiveBeta(beta_raw, p.beta_activation) : 1.0f;
    const float delta = beta_t * (vv - r);

    if (t < capture_count) {
      float* update_decay = StateUpdateDecay(pack, p, b, t, hv, DK, d_v);
      if (decay_per_key_dim) {
        if (blockIdx.z == 0 && warp == 0 && update_decay != nullptr) {
#pragma unroll
          for (int i = 0; i < kRegs; ++i) {
            update_decay[lane + i * 32] = g_regs[i];
          }
        }
      } else if (blockIdx.z == 0 && warp == 0 && lane == 0 && update_decay != nullptr) {
        *update_decay = decay_scalar;
      }
      float* update_key = StateUpdateKey(pack, p, b, t, hk, DK, d_v);
      if (blockIdx.z == 0 && warp == 0 && hv == hk * p.num_heads_v / p.num_heads_k &&
          update_key != nullptr) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
          update_key[lane + i * 32] = kv[i];
        }
      }
      float* update_delta = StateUpdateDelta(pack, p, b, t, hv, DK, d_v);
      if (lane == 0 && update_delta != nullptr) {
        update_delta[col] = delta;
      }
    }

    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      s[i] += kv[i] * delta;
      o += s[i] * qv[i];
    }
    o = WarpReduceK<DK>(o);
    if (lane == 0) {
      pack.output[tok * v_stride + hv * d_v + col] =
          static_cast<T>(p.scale * o);
    }
  }

  if (pack.final_state != nullptr && !deferred_row) {
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      pack.final_state[st_off + lane + i * 32] = s[i];
    }
  }
}

// ---------------------------------------------------------------------------
// Windowed recurrent engine for long rows with DK = 128: prefill of the value heads the chunked engines leave to
// the recurrence (for example 64-wide gated DeltaProduct rows). Rows are applied kWindowedRows (W) at a time. With
// s0 the column's state when the window starts, alpha_t the row decay, A_j = alpha_0 ... alpha_j and
// D_ij = alpha_{i+1} ... alpha_j, the recurrence gives
//   retrieval_j = A_j (s0 . k_j) + sum_{i<j}  D_ij delta_i (k_i . k_j)
//   o_j / scale = A_j (s0 . q_j) + sum_{i<=j} D_ij delta_i (k_i . q_j)
//   s_end       = A_last s0 + sum_i D_i,last delta_i k_i
// with k and q L2-normalized. Only the products with the state depend on the previous window, so
// GatedDeltaNetWindowPrepKernel computes everything else for all windows in parallel, one record per (window,
// v-head): the decays, the update rates, the reciprocal norms of the raw rows and their normalized key/key and
// key/query products. GatedDeltaNetWindowScanKernel then walks the windows: eight lanes carry a value column (16
// state elements each, element m at key index (m / 4) * 32 + sub * 4 + m % 4), so a reduction is three shuffles,
// and all of a CTA's threads stage the coming windows' rows and records into a shared-memory ring with cp.async.
// It is GatedDeltaNetDecodeWarpKernel's recurrence reassociated in FP32.
//
// Record (kWindowedRecordFloats floats): alpha[W], beta[W], rk[W], rq[W], kk for i < j (row-major pairs), kq for
// i <= j (row-major pairs). Record (b, w) of the window starting at row r of the packed rows is r / W + b.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ReduceColumn8(float v) {
  v += __shfl_xor_sync(0xffffffff, v, 4);
  v += __shfl_xor_sync(0xffffffff, v, 2);
  v += __shfl_xor_sync(0xffffffff, v, 1);
  return v;
}

template <typename T>
using Packed4 = std::conditional_t<sizeof(T) == 4, float4, uint2>;  // four consecutive elements of T

template <typename T>
__device__ __forceinline__ void UnpackPacked4(const Packed4<T>& v, float* out) {
  const T* e = reinterpret_cast<const T*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = static_cast<float>(e[i]);
}

constexpr int kWinW = kWindowedRows;
constexpr int kRecAlpha = 0;
constexpr int kRecBeta = kWinW;
constexpr int kRecRk = 2 * kWinW;
constexpr int kRecRq = 3 * kWinW;
constexpr int kRecKk = 4 * kWinW;
constexpr int kRecKq = kRecKk + kWinW * (kWinW - 1) / 2;
static_assert(kRecKq + kWinW * (kWinW + 1) / 2 <= kWindowedRecordFloats && kWindowedRecordFloats % 4 == 0,
              "window record layout");
constexpr int kWindowedColumnsPerWarp = 4;
constexpr int kWindowedWarps = 4;
constexpr int kWindowedStages = 8;
constexpr int kWindowPrepWarps = 8;
// Ragged batches launch at most this many window blocks along x; each block strides over the windows of its sequence.
constexpr unsigned kWindowPrepMaxBlocksX = 1024;

__host__ __device__ constexpr int WinKkIndex(int i, int j) { return i * (2 * kWinW - i - 1) / 2 + (j - i - 1); }
__host__ __device__ constexpr int WinKqIndex(int i, int j) { return i * (2 * kWinW - i + 1) / 2 + (j - i); }

__device__ __forceinline__ int64_t WindowRecordIndex(int64_t tok_base, int w, int b) {
  return (tok_base + static_cast<int64_t>(w) * kWinW) / kWinW + b;
}

__device__ __forceinline__ void WinCpAsync16(void* dst, const void* src) {
  const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem), "l"(src) : "memory");
}
__device__ __forceinline__ void WinCpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void WinCpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ uint32_t WinSmemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void WinMbarInit(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(WinSmemAddr(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void WinMbarArrive(uint64_t* bar) {
  asm volatile("{\n .reg .b64 state;\n mbarrier.arrive.shared.b64 state, [%0];\n}\n" ::"r"(WinSmemAddr(bar))
               : "memory");
}
// Arrives once the executing thread's earlier cp.async copies have landed.
__device__ __forceinline__ void WinMbarArriveOnCopies(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(WinSmemAddr(bar)) : "memory");
}
__device__ __forceinline__ void WinMbarWait(uint64_t* bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(WinSmemAddr(bar)), "r"(parity)
        : "memory");
  } while (!done);
}

// One warp per (window, v-head); lane l holds elements 4l .. 4l + 3 of each row's key and query.
template <typename T, bool InputTypeGates, bool PackedQkv>
__device__ __forceinline__ void GatedDeltaNetWindowPrepWindow(VariantPack<T> pack, KernelParams p, int d_v, int hv,
                                                              int b, int w, int64_t tok_base, int64_t seq_len) {
  constexpr int DK = 128;
  const int lane = threadIdx.x;
  const int64_t row0 = static_cast<int64_t>(w) * kWinW;
  if (row0 >= seq_len) return;
  const int nw = static_cast<int>(min(static_cast<int64_t>(kWinW), seq_len - row0));
  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;
  const int64_t packed_stride = (static_cast<int64_t>(p.num_heads_q) + p.num_heads_k) * DK +
                                static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t q_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_q) * DK;
  const int64_t k_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_k) * DK;
  const bool needs_decay = pack.decay != nullptr && (p.update_rule == UpdateRule::kGated ||
                                                     p.update_rule == UpdateRule::kGatedDelta);

  float k[kWinW][4], q[kWinW][4];
#pragma unroll
  for (int j = 0; j < kWinW; ++j) {
    if (j < nw) {
      const int64_t tok = tok_base + row0 + j;
      UnpackPacked4<T>(*reinterpret_cast<const Packed4<T>*>(pack.key + tok * k_stride + hk * DK + lane * 4), k[j]);
      UnpackPacked4<T>(*reinterpret_cast<const Packed4<T>*>(pack.query + tok * q_stride + hq * DK + lane * 4), q[j]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) k[j][i] = q[j][i] = 0.0f;
    }
  }
  float rec[kWindowedRecordFloats];
#pragma unroll
  for (int t = 0; t < kWindowedRecordFloats; ++t) rec[t] = 0.0f;
  const float l2_eps = (p.gate_activation == GateActivation::kSigmoidDecay) ? 1e-6f : 1e-12f;
#pragma unroll
  for (int j = 0; j < kWinW; ++j) {
    float nk = 0.0f, nq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      nk += k[j][i] * k[j][i];
      nq += q[j][i] * q[j][i];
    }
    nk = WarpReduceK<DK>(nk);
    nq = WarpReduceK<DK>(nq);
    rec[kRecRk + j] = p.qk_l2_norm ? rsqrtf(nk + l2_eps) : 1.0f;
    rec[kRecRq + j] = p.qk_l2_norm ? rsqrtf(nq + l2_eps) : 1.0f;
  }
#pragma unroll
  for (int i = 0; i < kWinW; ++i) {
    // Normalize operands before the dot products so raw q/k magnitudes cannot overflow the accumulation.
    const float rk_i = rec[kRecRk + i];
#pragma unroll
    for (int j = i; j < kWinW; ++j) {
      if (j > i) {
        float d = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) d += (k[i][e] * rk_i) * (k[j][e] * rec[kRecRk + j]);
        rec[kRecKk + WinKkIndex(i, j)] = WarpReduceK<DK>(d);
      }
      float d = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) d += (k[i][e] * rk_i) * (q[j][e] * rec[kRecRq + j]);
      rec[kRecKq + WinKqIndex(i, j)] = WarpReduceK<DK>(d);
    }
  }
#pragma unroll
  for (int j = 0; j < kWinW; ++j) {
    if (j < nw) {
      const int64_t gi = (tok_base + row0 + j) * p.num_heads_v + hv;
      rec[kRecAlpha + j] =
          needs_decay ? __expf(EffectiveDecay(LoadGate<T>(pack.decay, gi, InputTypeGates), pack.a_log, pack.dt_bias,
                                              hv, p.gate_activation, p.gate_lower_bound))
                      : 1.0f;
      rec[kRecBeta + j] =
          pack.beta != nullptr ? EffectiveBeta(LoadGate<T>(pack.beta, gi, InputTypeGates), p.beta_activation) : 1.0f;
    }
  }
  float value = 0.0f;
#pragma unroll
  for (int t = 0; t < kWindowedRecordFloats; ++t) value = lane == t ? rec[t] : value;
  if (lane < kWindowedRecordFloats) {
    float* records = reinterpret_cast<float*>(pack.workspace);
    records[(WindowRecordIndex(tok_base, w, b) * p.num_heads_v + hv) * kWindowedRecordFloats + lane] = value;
  }
}

template <typename T, bool InputTypeGates, bool PackedQkv>
__global__ __launch_bounds__(32 * kWindowPrepWarps) void GatedDeltaNetWindowPrepKernel(VariantPack<T> pack,
                                                                                       KernelParams p, int d_v) {
  const int hv = blockIdx.z * kWindowPrepWarps + threadIdx.y;
  const int b = blockIdx.y;
  if (hv >= p.num_heads_v) return;
  int64_t tok_base, seq_len;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len);
  const int64_t num_windows = (seq_len + kWinW - 1) / kWinW;
  for (int64_t w = blockIdx.x; w < num_windows; w += gridDim.x) {
    GatedDeltaNetWindowPrepWindow<T, InputTypeGates, PackedQkv>(pack, p, d_v, hv, b, static_cast<int>(w), tok_base,
                                                                seq_len);
  }
}

// kWarps consumer warps own kWindowedColumnsPerWarp value columns each; one more warp stages the windows' rows and
// records into a ring of kStages slots with cp.async. A slot's `full` barrier completes when the producer's copies
// into it have landed, its `empty` barrier when every consumer warp is done with it, so the consumers never wait on
// each other and the producer runs up to kStages windows ahead.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
// The host launches this kernel only for sm_80+ (WindowedRecurrentShapeOk), so this stub is never run.
template <typename T, int kWarps, int kStages, bool PackedQkv>
__global__ void GatedDeltaNetWindowScanKernel(VariantPack<T>, KernelParams, int) {}
#else
template <typename T, int kWarps, int kStages, bool PackedQkv>
__global__ __launch_bounds__(32 * (kWarps + 1)) void GatedDeltaNetWindowScanKernel(VariantPack<T> pack,
                                                                                   KernelParams p, int d_v) {
  constexpr int DK = 128;
  constexpr int kElems = DK / 8;
  constexpr int kCols = kWarps * kWindowedColumnsPerWarp;
  constexpr int kPerChunk = 16 / static_cast<int>(sizeof(T));  // elements of T in a 16-byte copy
  constexpr int kRowChunks = DK / kPerChunk;
  constexpr int kVChunks = kCols / kPerChunk;
  constexpr int kRecChunks = kWindowedRecordFloats / 4;
  constexpr int kKeyEnd = kWinW * kRowChunks;
  constexpr int kQueryEnd = 2 * kKeyEnd;
  constexpr int kValueEnd = kQueryEnd + kWinW * kVChunks;
  constexpr int kChunks = kValueEnd + kRecChunks;
  struct alignas(16) Stage {
    T k[kWinW][DK];
    T q[kWinW][DK];
    T v[kWinW][kCols];
    float rec[kWindowedRecordFloats];
  };
  static_assert(sizeof(Stage) % 16 == 0 && (kWinW * DK * sizeof(T)) % 16 == 0 && (kWinW * kCols * sizeof(T)) % 16 == 0,
                "16-byte staging");
  __shared__ Stage ring[kStages];
  __shared__ uint64_t full[kStages];
  __shared__ uint64_t empty[kStages];

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int sub = lane & 7;
  const int b = blockIdx.x, hv = blockIdx.y;
  const int col0 = blockIdx.z * kCols;
  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  const int nwin = (seq_len + kWinW - 1) / kWinW;

  const int64_t packed_stride = (static_cast<int64_t>(p.num_heads_q) + p.num_heads_k) * DK +
                                static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t q_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_q) * DK;
  const int64_t k_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_k) * DK;
  const int64_t v_stride = static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t v_input_stride = PackedQkv ? packed_stride : v_stride;

  if (warp == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < kStages; ++i) {
      WinMbarInit(&full[i], 32);
      WinMbarInit(&empty[i], kWarps);
    }
  }
  __syncthreads();

  if (warp == kWarps) {
    // Producer: window w's rows (rows past the end repeat the last one; their record entries are zero and unused).
    const float* records = reinterpret_cast<const float*>(pack.workspace);
    for (int w = 0; w < nwin; ++w) {
      const int slot = w % kStages;
      if (w >= kStages) WinMbarWait(&empty[slot], ((w / kStages) - 1) & 1);
      Stage& st = ring[slot];
      const int64_t row0 = static_cast<int64_t>(w) * kWinW;
      for (int c = lane; c < kChunks; c += 32) {
        if (c < kQueryEnd) {
          const bool is_key = c < kKeyEnd;
          const int cc = is_key ? c : c - kKeyEnd;
          const int j = cc / kRowChunks, part = cc % kRowChunks;
          const int64_t tok = tok_base + min(row0 + j, static_cast<int64_t>(seq_len - 1));
          const T* src = is_key ? pack.key + tok * k_stride + hk * DK : pack.query + tok * q_stride + hq * DK;
          WinCpAsync16(is_key ? &st.k[j][part * kPerChunk] : &st.q[j][part * kPerChunk], src + part * kPerChunk);
        } else if (c < kValueEnd) {
          const int cc = c - kQueryEnd;
          const int j = cc / kVChunks, part = cc % kVChunks;
          const int64_t tok = tok_base + min(row0 + j, static_cast<int64_t>(seq_len - 1));
          WinCpAsync16(&st.v[j][part * kPerChunk],
                       pack.value + tok * v_input_stride + hv * d_v + col0 + part * kPerChunk);
        } else {
          const int part = c - kValueEnd;
          WinCpAsync16(&st.rec[part * 4],
                       records + (WindowRecordIndex(tok_base, w, b) * p.num_heads_v + hv) * kWindowedRecordFloats +
                           part * 4);
        }
      }
      WinMbarArriveOnCopies(&full[slot]);
    }
    WinCpAsyncWait<0>();
    return;
  }

  const int local_col = warp * kWindowedColumnsPerWarp + (lane >> 3);
  const int col = col0 + local_col;
  const int capture_count = CaptureCount(pack, p, b, seq_len);
  const int64_t st_off =
      (static_cast<int64_t>(b) * p.num_heads_v + hv) * static_cast<int64_t>(d_v) * DK + static_cast<int64_t>(col) * DK;
  const bool needs_retrieval = p.update_rule == UpdateRule::kDelta || p.update_rule == UpdateRule::kGatedDelta;

  float s[kElems];
#pragma unroll
  for (int seg = 0; seg < 4; ++seg) {
    const float4 v = pack.initial_state != nullptr
                         ? *reinterpret_cast<const float4*>(pack.initial_state + st_off + seg * 32 + sub * 4)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    s[seg * 4 + 0] = v.x;
    s[seg * 4 + 1] = v.y;
    s[seg * 4 + 2] = v.z;
    s[seg * 4 + 3] = v.w;
  }
  const int pending = PendingCount(pack, p, b);
  if (pending > 0) {
    // The host only routes scalar decay here.
    const float* pending_row =
        pack.pending_state_update + static_cast<int64_t>(b) * CapsuleOffsetsFor(p, 0, hv, hk, DK, d_v).row_width;
    for (int t = 0; t < pending; ++t) {
      const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, DK, d_v);
      const float decay = pending_row[o.decay];
      const float delta = pending_row[o.delta + col];
#pragma unroll
      for (int m = 0; m < kElems; ++m) {
        s[m] *= decay;
        s[m] = fmaf(pending_row[o.key + (m / 4) * 32 + sub * 4 + m % 4], delta, s[m]);
      }
    }
  }
  const bool deferred_row = IsDeferredRow(pack, p, b, seq_len);
  auto store_state = [&]() {
#pragma unroll
    for (int seg = 0; seg < 4; ++seg) {
      *reinterpret_cast<float4*>(pack.final_state + st_off + seg * 32 + sub * 4) =
          make_float4(s[seg * 4 + 0], s[seg * 4 + 1], s[seg * 4 + 2], s[seg * 4 + 3]);
    }
  };
  // Each lane rewrites only the elements it read, so initial_state may alias final_state.
  if (deferred_row && pack.final_state != nullptr) store_state();

  for (int w = 0; w < nwin; ++w) {
    const int slot = w % kStages;
    WinMbarWait(&full[slot], (w / kStages) & 1);
    const Stage& st = ring[slot];
    const int nw = min(kWinW, seq_len - w * kWinW);
    float rec[kWindowedRecordFloats];
#pragma unroll
    for (int i = 0; i < kRecChunks; ++i) {
      const float4 r4 = *reinterpret_cast<const float4*>(&st.rec[i * 4]);
      rec[i * 4 + 0] = r4.x;
      rec[i * 4 + 1] = r4.y;
      rec[i * 4 + 2] = r4.z;
      rec[i * 4 + 3] = r4.w;
    }
    float kf[kWinW][kElems], qf[kWinW][kElems];
#pragma unroll
    for (int j = 0; j < kWinW; ++j) {
#pragma unroll
      for (int seg = 0; seg < 4; ++seg) {
        UnpackPacked4<T>(*reinterpret_cast<const Packed4<T>*>(&st.k[j][seg * 32 + sub * 4]), &kf[j][seg * 4]);
        UnpackPacked4<T>(*reinterpret_cast<const Packed4<T>*>(&st.q[j][seg * 32 + sub * 4]), &qf[j][seg * 4]);
      }
    }
    float vv[kWinW];
#pragma unroll
    for (int j = 0; j < kWinW; ++j) vv[j] = static_cast<float>(st.v[j][local_col]);
    // Every read of the slot is in registers: hand it back to the producer.
    __syncwarp();
    if (lane == 0) WinMbarArrive(&empty[slot]);

    float sk[kWinW], sq[kWinW];
#pragma unroll
    for (int j = 0; j < kWinW; ++j) {
      float dk = 0.0f, dq = 0.0f;
#pragma unroll
      for (int m = 0; m < kElems; ++m) {
        dk = fmaf(s[m], kf[j][m], dk);
        dq = fmaf(s[m], qf[j][m], dq);
      }
      sk[j] = needs_retrieval ? ReduceColumn8(dk) * rec[kRecRk + j] : 0.0f;
      sq[j] = ReduceColumn8(dq) * rec[kRecRq + j];
    }

    float delta[kWinW], dcur[kWinW];
    float a_cum = 1.0f;
#pragma unroll
    for (int j = 0; j < kWinW; ++j) {
      delta[j] = 0.0f;
      dcur[j] = 0.0f;
      if (j >= nw) continue;
      const float alpha = rec[kRecAlpha + j];
      a_cum *= alpha;
#pragma unroll
      for (int i = 0; i < j; ++i) dcur[i] *= alpha;
      float r = 0.0f;
      if (needs_retrieval) {
        r = a_cum * sk[j];
#pragma unroll
        for (int i = 0; i < j; ++i) r = fmaf(dcur[i] * delta[i], rec[kRecKk + WinKkIndex(i, j)], r);
      }
      delta[j] = rec[kRecBeta + j] * (vv[j] - r);
      dcur[j] = 1.0f;
      float o = a_cum * sq[j];
#pragma unroll
      for (int i = 0; i <= j; ++i) o = fmaf(dcur[i] * delta[i], rec[kRecKq + WinKqIndex(i, j)], o);
      const int t = w * kWinW + j;
      if (sub == 0) pack.output[(tok_base + t) * v_stride + hv * d_v + col] = static_cast<T>(p.scale * o);

      if (t < capture_count) {
        float* update_decay = StateUpdateDecay(pack, p, b, t, hv, DK, d_v);
        if (blockIdx.z == 0 && warp == 0 && lane == 0 && update_decay != nullptr) *update_decay = alpha;
        float* update_key = StateUpdateKey(pack, p, b, t, hk, DK, d_v);
        if (blockIdx.z == 0 && warp == 0 && lane < 8 && hv == hk * p.num_heads_v / p.num_heads_k &&
            update_key != nullptr) {
#pragma unroll
          for (int m = 0; m < kElems; ++m) update_key[(m / 4) * 32 + sub * 4 + m % 4] = kf[j][m] * rec[kRecRk + j];
        }
        float* update_delta = StateUpdateDelta(pack, p, b, t, hv, DK, d_v);
        if (sub == 0 && update_delta != nullptr) update_delta[col] = delta[j];
      }
    }
    // s_end = A_last s0 + sum_i D_i,last delta_i k_i, with k_i normalized.
    float coef[kWinW];
#pragma unroll
    for (int i = 0; i < kWinW; ++i) coef[i] = dcur[i] * delta[i] * rec[kRecRk + i];
#pragma unroll
    for (int m = 0; m < kElems; ++m) {
      float v = a_cum * s[m];
#pragma unroll
      for (int i = 0; i < kWinW; ++i) v = fmaf(coef[i], kf[i][m], v);
      s[m] = v;
    }
  }

  if (pack.final_state != nullptr && !deferred_row) store_state();
}
#endif  // __CUDA_ARCH__ < 800

// ---------------------------------------------------------------------------
// Staged decode engine for the Qwen3.8 verify window: the QwenS2 geometry of the warp kernel above, at most
// kStagedMaxTokens tokens of one sequence.
//
// One CTA owns a v-head and kWarps * 4 value columns. Its warps first L2-normalize one token's q and k each,
// with exactly the warp kernel's arithmetic, into shared memory together with the token's decay and beta. The
// token loop then reads only shared memory and registers. Eight lanes carry a value column (ColumnDot8Lanes), so
// a warp completes the dot products of its four columns with three shuffle levels instead of five per column.
// The rows of a column are summed in a different order than in the warp kernel, so the results can differ from it
// in the last bits. GatedDeltaNetMixer runs this arithmetic.
//
// When pack.active_rows holds a count below the window, the later tokens are not run: their outputs are zero,
// their transitions are not captured and final_state is the state after the active tokens. GenAI commits a
// window that is shorter than all of its rows by replaying captured transitions, and it never accepts a token
// past the active rows, so neither the skipped outputs nor final_state is read in that case.
// ---------------------------------------------------------------------------
constexpr int kStagedMaxTokens = 8;
constexpr int kStagedLanesPerColumn = 8;
constexpr int kStagedColumnsPerWarp = 32 / kStagedLanesPerColumn;

template <typename T, int kWarps, bool InputTypeGates, int kNumHeadsV = 48>
__global__ __launch_bounds__(32 * kWarps) void GatedDeltaNetDecodeQwenStagedKernel(VariantPack<T> pack,
                                                                                   KernelParams p) {
  constexpr int DK = 128;
  constexpr int kDV = 128;
  constexpr int kRegs = DK / 32;
  static_assert(kStagedMaxTokens <= kStagedLanesPerColumn, "the lanes of a column hold the value of every token");
  p.num_heads_q = p.num_heads_k = 16;
  p.num_heads_v = kNumHeadsV;
  p.decay_per_key_dim_flag = 0;
  __shared__ __align__(16) float s_q[kStagedMaxTokens][DK];
  __shared__ __align__(16) float s_k[kStagedMaxTokens][DK];
  __shared__ float s_decay[kStagedMaxTokens];
  __shared__ float s_beta[kStagedMaxTokens];

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;
  const int j = lane % kStagedLanesPerColumn;
  const int col = (blockIdx.z * kWarps + warp) * kStagedColumnsPerWarp + lane / kStagedLanesPerColumn;
  const int seq_len = static_cast<int>(p.uniform_len);
  const int64_t tok_base = static_cast<int64_t>(b) * seq_len;
  int run_len = seq_len;
  if (pack.active_rows != nullptr && b == 0) {
    const int64_t active = *pack.active_rows;
    if (active > 0 && active < seq_len) run_len = static_cast<int>(active);
  }
  const int capture_count = min(CaptureCount(pack, p, b, seq_len), run_len);

  const int64_t packed_stride = (static_cast<int64_t>(p.num_heads_q) + p.num_heads_k) * DK +
                                static_cast<int64_t>(p.num_heads_v) * kDV;
  const int64_t v_stride = static_cast<int64_t>(p.num_heads_v) * kDV;
  const int64_t st_off = (static_cast<int64_t>(b) * p.num_heads_v + hv) * kDV * DK + static_cast<int64_t>(col) * DK;

  // Pending transitions (deferred state updates) are loaded together with the state so their latency overlaps.
  constexpr int kFoldRegs = 4;
  const int pending = PendingCount(pack, p, b);
  const float* pending_row =
      pending > 0 ? pack.pending_state_update +
                        static_cast<int64_t>(b) * CapsuleOffsetsFor(p, 0, hv, hk, DK, kDV).row_width
                  : nullptr;
  float4 fold_key[kFoldRegs][4];
  float fold_decay[kFoldRegs];
  float fold_delta[kFoldRegs];
#pragma unroll
  for (int t = 0; t < kFoldRegs; ++t) {
    if (t < pending) {
      const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, DK, kDV);
      fold_decay[t] = pending_row[o.decay];
      fold_delta[t] = pending_row[o.delta + col];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float* kp = pending_row + o.key + 32 * i + 4 * j;
        fold_key[t][i] = make_float4(kp[0], kp[1], kp[2], kp[3]);
      }
    }
  }

  float4 st[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    st[i] = pack.initial_state != nullptr
                ? *reinterpret_cast<const float4*>(pack.initial_state + st_off + 32 * i + 4 * j)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (pending > 0) {
    for (int t = 0; t < pending; ++t) {
      float decay, delta;
      float4 kk[4];
      if (t < kFoldRegs) {
        // Indexing the register arrays needs a compile-time index.
#pragma unroll
        for (int u = 0; u < kFoldRegs; ++u) {
          if (u == t) {
            decay = fold_decay[u];
            delta = fold_delta[u];
#pragma unroll
            for (int i = 0; i < 4; ++i) kk[i] = fold_key[u][i];
          }
        }
      } else {
        const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, DK, kDV);
        decay = pending_row[o.decay];
        delta = pending_row[o.delta + col];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float* kp = pending_row + o.key + 32 * i + 4 * j;
          kk[i] = make_float4(kp[0], kp[1], kp[2], kp[3]);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        st[i].x = fmaf(kk[i].x, delta, st[i].x * decay);
        st[i].y = fmaf(kk[i].y, delta, st[i].y * decay);
        st[i].z = fmaf(kk[i].z, delta, st[i].z * decay);
        st[i].w = fmaf(kk[i].w, delta, st[i].w * decay);
      }
    }
  }
  // Padded replays run only the active prefix, so deferral compares the capture against run_len, the same length
  // capture_count is clamped to. Comparing against the padded window would commit the captured transitions and also
  // return them for replay.
  const bool deferred_row = IsDeferredRow(pack, p, b, run_len);
  if (deferred_row && pack.final_state != nullptr) {
#pragma unroll
    for (int i = 0; i < 4; ++i) *reinterpret_cast<float4*>(pack.final_state + st_off + 32 * i + 4 * j) = st[i];
  }
  // Lane j of a column holds token j's value of the column.
  const float v_lane =
      j < run_len ? static_cast<float>(pack.value[(tok_base + j) * packed_stride + hv * kDV + col]) : 0.0f;

  for (int t = warp; t < run_len; t += kWarps) {
    const int64_t tok = tok_base + t;
    const int64_t gi = tok * p.num_heads_v + hv;
    float kv[kRegs], qv[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      const int k = lane + i * 32;
      kv[i] = static_cast<float>(pack.key[tok * packed_stride + hk * DK + k]);
      qv[i] = static_cast<float>(pack.query[tok * packed_stride + hq * DK + k]);
    }
    float nq = 0.0f, nk = 0.0f;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      nq += qv[i] * qv[i];
      nk += kv[i] * kv[i];
    }
    const float rq = rsqrtf(WarpReduceK<DK>(nq) + 1e-12f);
    const float rk = rsqrtf(WarpReduceK<DK>(nk) + 1e-12f);
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      s_q[t][lane + i * 32] = qv[i] * rq;
      s_k[t][lane + i * 32] = kv[i] * rk;
    }
    if (lane == 0) {
      s_decay[t] = __expf(EffectiveDecay(LoadGate<T>(pack.decay, gi, InputTypeGates), pack.a_log, pack.dt_bias, hv,
                                         GateActivation::kSoftplusDecay, p.gate_lower_bound));
      s_beta[t] = EffectiveBeta(LoadGate<T>(pack.beta, gi, InputTypeGates), BetaActivation::kSigmoid);
    }
  }
  __syncthreads();

  const int column_lane0 = lane & ~(kStagedLanesPerColumn - 1);
  for (int t = 0; t < run_len; ++t) {
    float4 kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kk[i] = *reinterpret_cast<const float4*>(&s_k[t][32 * i + 4 * j]);
      qq[i] = *reinterpret_cast<const float4*>(&s_q[t][32 * i + 4 * j]);
    }
    const float decay_scalar = s_decay[t];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      st[i].x *= decay_scalar;
      st[i].y *= decay_scalar;
      st[i].z *= decay_scalar;
      st[i].w *= decay_scalar;
    }
    const float retrieved = ColumnDot8Lanes(st, kk);
    const float delta = s_beta[t] * (__shfl_sync(0xffffffffu, v_lane, column_lane0 + t) - retrieved);

    if (t < capture_count) {
      float* update_decay = StateUpdateDecay(pack, p, b, t, hv, DK, kDV);
      if (blockIdx.z == 0 && warp == 0 && lane == 0 && update_decay != nullptr) *update_decay = decay_scalar;
      float* update_key = StateUpdateKey(pack, p, b, t, hk, DK, kDV);
      if (blockIdx.z == 0 && warp == 0 && hv == hk * p.num_heads_v / p.num_heads_k && update_key != nullptr) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) update_key[lane + i * 32] = s_k[t][lane + i * 32];
      }
      float* update_delta = StateUpdateDelta(pack, p, b, t, hv, DK, kDV);
      if (j == 0 && update_delta != nullptr) update_delta[col] = delta;
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      st[i].x = fmaf(kk[i].x, delta, st[i].x);
      st[i].y = fmaf(kk[i].y, delta, st[i].y);
      st[i].z = fmaf(kk[i].z, delta, st[i].z);
      st[i].w = fmaf(kk[i].w, delta, st[i].w);
    }
    const float out = ColumnDot8Lanes(st, qq);
    if (j == 0) pack.output[(tok_base + t) * v_stride + hv * kDV + col] = static_cast<T>(p.scale * out);
  }
  if (j == 0) {
    for (int t = run_len; t < seq_len; ++t) pack.output[(tok_base + t) * v_stride + hv * kDV + col] = static_cast<T>(0.0f);
  }

  if (pack.final_state != nullptr && !deferred_row) {
#pragma unroll
    for (int i = 0; i < 4; ++i) *reinterpret_cast<float4*>(pack.final_state + st_off + 32 * i + 4 * j) = st[i];
  }
}

// ---------------------------------------------------------------------------
// Generic recurrent engine: any head geometry the warp kernel cannot take.
// One CTA per (sequence, v-head); the [DK x DV] state lives in shared memory.
// ---------------------------------------------------------------------------
template <typename T, int kThreads, bool InputTypeGates>
__global__ __launch_bounds__(kThreads) void GatedDeltaNetRecurrentKernel(VariantPack<T> pack,
                                                                         KernelParams p, int d_k,
                                                                         int d_v) {
  extern __shared__ float rsmem[];
  float* S = rsmem;                          // [d_k][d_v]
  float* kbuf = S + d_k * d_v;               // [d_k]
  float* qbuf = kbuf + d_k;                  // [d_k]
  float* rbuf = qbuf + d_k;                  // [max(d_v, 2)], see RecurrentSmemBytes
  float* gbuf = rbuf + (d_v > 2 ? d_v : 2);  // [d_k] per-key-dim decay

  const int b = blockIdx.x, hv = blockIdx.y;
  const int tid = threadIdx.x;
  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  // Uniform across the CTA: seq_len depends only on blockIdx.x.
  if ((p.state_update_tail_pass || p.short_row_tail_pass) &&
      !IsRecurrentTailRow(pack, p, b, seq_len)) {
    return;
  }
  const int capture_count = CaptureCount(pack, p, b, seq_len);

  const int64_t q_stride = static_cast<int64_t>(p.num_heads_q) * d_k;
  const int64_t k_stride = static_cast<int64_t>(p.num_heads_k) * d_k;
  const int64_t v_stride = static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t st_off = (static_cast<int64_t>(b) * p.num_heads_v + hv) *
                         static_cast<int64_t>(d_v) * d_k;

  const bool needs_decay = pack.decay != nullptr &&
                           (p.update_rule == UpdateRule::kGated ||
                            p.update_rule == UpdateRule::kGatedDelta);
  const bool needs_retrieval =
      p.update_rule == UpdateRule::kDelta || p.update_rule == UpdateRule::kGatedDelta;
  const bool decay_per_key_dim = p.decay_per_key_dim_flag != 0;

  // Read the whole incoming state before anything is written back: initial_state and
  // final_state are permitted to be the same allocation.
  const int pending = PendingCount(pack, p, b);
  for (int idx = tid; idx < d_k * d_v; idx += kThreads) {
    const int r = idx / d_v, c = idx % d_v;
    float s0 = pack.initial_state != nullptr
                   ? pack.initial_state[st_off + static_cast<int64_t>(c) * d_k + r]
                   : 0.0f;
    if (pending > 0) s0 = ApplyPendingElement(pack, p, b, pending, hv, hk, c, r, d_k, d_v, s0);
    S[idx] = s0;
  }
  __syncthreads();
  const bool deferred_row = IsDeferredRow(pack, p, b, seq_len);
  if (deferred_row && pack.final_state != nullptr) {
    for (int idx = tid; idx < d_k * d_v; idx += kThreads) {
      const int r = idx / d_v, c = idx % d_v;
      pack.final_state[st_off + static_cast<int64_t>(c) * d_k + r] = S[idx];
    }
  }

  for (int t = 0; t < seq_len; ++t) {
    const int64_t tok = tok_base + t;
    const int64_t gi = tok * p.num_heads_v + hv;

    for (int i = tid; i < d_k; i += kThreads) {
      kbuf[i] = (float)pack.key[tok * k_stride + hk * d_k + i];
      qbuf[i] = (float)pack.query[tok * q_stride + hq * d_k + i];
    }
    if (needs_decay && decay_per_key_dim) {
      for (int i = tid; i < d_k; i += kThreads) {
        const float raw = LoadGate<T>(pack.decay, (tok * p.num_heads_v + hv) * d_k + i, InputTypeGates);
        gbuf[i] = __expf(EffectiveDecay(raw, pack.a_log, pack.dt_bias, hv, i, d_k,
                                        p.dt_bias_per_key_dim_flag != 0, p.gate_lower_bound,
                                        p.gate_activation));
      }
    }
    __syncthreads();

    if (p.qk_l2_norm) {
      if (tid == 0) {
        float sq = 0.0f, sk = 0.0f;
        for (int i = 0; i < d_k; ++i) {
          sq += qbuf[i] * qbuf[i];
          sk += kbuf[i] * kbuf[i];
        }
        const float l2_eps = (p.gate_activation == GateActivation::kSigmoidDecay) ? 1e-6f : 1e-12f;
        rbuf[0] = rsqrtf(sq + l2_eps);
        rbuf[1] = rsqrtf(sk + l2_eps);
      }
      __syncthreads();
      const float rq = rbuf[0], rk = rbuf[1];
      for (int i = tid; i < d_k; i += kThreads) {
        qbuf[i] *= rq;
        kbuf[i] *= rk;
      }
      __syncthreads();
    }

    const float g_scalar =
        (needs_decay && !decay_per_key_dim)
            ? __expf(EffectiveDecay(LoadGate<T>(pack.decay, gi, InputTypeGates), pack.a_log, pack.dt_bias, hv,
                                    p.gate_activation, p.gate_lower_bound))
            : 1.0f;
    const float beta_t =
        pack.beta != nullptr ? EffectiveBeta(LoadGate<T>(pack.beta, gi, InputTypeGates), p.beta_activation) : 1.0f;

    // Decay, then retrieval against the decayed state.
    for (int idx = tid; idx < d_k * d_v; idx += kThreads) {
      const int r = idx / d_v;
      S[idx] *= decay_per_key_dim ? gbuf[r] : g_scalar;
    }
    __syncthreads();

    for (int c = tid; c < d_v; c += kThreads) {
      float acc = 0.0f;
      if (needs_retrieval) {
        for (int r = 0; r < d_k; ++r) acc += S[r * d_v + c] * kbuf[r];
      }
      const float vv = (float)pack.value[tok * v_stride + hv * d_v + c];
      rbuf[c] = beta_t * (vv - acc);
    }
    __syncthreads();

    if (t < capture_count) {
      float* update_decay = StateUpdateDecay(pack, p, b, t, hv, d_k, d_v);
      if (decay_per_key_dim) {
        if (update_decay != nullptr) {
          for (int r = tid; r < d_k; r += kThreads) {
            update_decay[r] = needs_decay ? gbuf[r] : 1.0f;
          }
        }
      } else if (tid == 0 && update_decay != nullptr) {
        *update_decay = g_scalar;
      }
      float* update_key = StateUpdateKey(pack, p, b, t, hk, d_k, d_v);
      if (hv == hk * p.num_heads_v / p.num_heads_k && update_key != nullptr) {
        for (int r = tid; r < d_k; r += kThreads) {
          update_key[r] = kbuf[r];
        }
      }
      float* update_delta = StateUpdateDelta(pack, p, b, t, hv, d_k, d_v);
      if (update_delta != nullptr) {
        for (int c = tid; c < d_v; c += kThreads) {
          update_delta[c] = rbuf[c];
        }
      }
    }

    for (int idx = tid; idx < d_k * d_v; idx += kThreads) {
      const int r = idx / d_v, c = idx % d_v;
      S[idx] += kbuf[r] * rbuf[c];
    }
    __syncthreads();

    for (int c = tid; c < d_v; c += kThreads) {
      float acc = 0.0f;
      for (int r = 0; r < d_k; ++r) acc += S[r * d_v + c] * qbuf[r];
      pack.output[tok * v_stride + hv * d_v + c] = (T)(p.scale * acc);
    }

    __syncthreads();
  }

  if (pack.final_state != nullptr && !deferred_row) {
    for (int idx = tid; idx < d_k * d_v; idx += kThreads) {
      const int r = idx / d_v, c = idx % d_v;
      pack.final_state[st_off + static_cast<int64_t>(c) * d_k + r] = S[idx];
    }
  }
}

constexpr int kRecurrentThreads = 256;
constexpr int kDecodeWarps = kRecurrentThreads / 32;

template <typename T, int DK, bool InputTypeGates, bool PackedQkv>
__global__ __launch_bounds__(32) void GatedDeltaNetTreeDecodeWarpKernel(
    VariantPack<T> pack, KernelParams p, int d_v) {
  constexpr int kMaxTreeNodes = 32;
  constexpr int kRegs = DK / 32;
  extern __shared__ float smem_tree[];

  const int lane = threadIdx.x;
  const int b = blockIdx.x, hv = blockIdx.y;
  const int col = blockIdx.z;
  if (col >= d_v) return;

  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  if ((p.state_update_tail_pass || p.short_row_tail_pass) &&
      !IsRecurrentTailRow(pack, p, b, seq_len)) {
    return;
  }
  const int capture_count = CaptureCount(pack, p, b, seq_len);

  const int64_t packed_stride = (static_cast<int64_t>(p.num_heads_q) + p.num_heads_k) * DK +
                                static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t q_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_q) * DK;
  const int64_t k_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_k) * DK;
  const int64_t v_stride = static_cast<int64_t>(p.num_heads_v) * d_v;
  const int64_t v_input_stride = PackedQkv ? packed_stride : v_stride;
  const int64_t st_off =
      (static_cast<int64_t>(b) * p.num_heads_v + hv) * static_cast<int64_t>(d_v) * DK +
      static_cast<int64_t>(col) * DK;

  // A malformed tree can only reach the kernel on CUDA graph replay. Like an eager rejection it consumes nothing:
  // NaN output, final_state equal to initial_state (pending transitions not folded), no state_update capture.
  const tree_verify_device::TreeRowKind row_kind =
      tree_verify_device::TreeRowKindWarp(pack.tree_parent_ids, tok_base, seq_len, lane);
  if (row_kind == tree_verify_device::TreeRowKind::kInvalid) {
    const T nan_output = static_cast<T>(tree_verify_device::InvalidTreeRowOutput());
    for (int t = lane; t < seq_len; t += 32) {
      pack.output[(tok_base + t) * v_stride + hv * d_v + col] = nan_output;
    }
    if (pack.final_state != nullptr && pack.final_state != pack.initial_state) {
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        const int k = lane + i * 32;
        pack.final_state[st_off + k] = pack.initial_state != nullptr ? pack.initial_state[st_off + k] : 0.0f;
      }
    }
    return;
  }

  const bool needs_decay = pack.decay != nullptr && (p.update_rule == UpdateRule::kGated ||
                                                     p.update_rule == UpdateRule::kGatedDelta);
  const bool needs_retrieval =
      p.update_rule == UpdateRule::kDelta || p.update_rule == UpdateRule::kGatedDelta;
  const bool decay_per_key_dim = p.decay_per_key_dim_flag != 0;

  const int pending = PendingCount(pack, p, b);
  const float* pending_row =
      pending > 0 ? pack.pending_state_update +
                        static_cast<int64_t>(b) * CapsuleOffsetsFor(p, 0, hv, hk, DK, d_v).row_width
                  : nullptr;

  float s0[kRegs];
#pragma unroll
  for (int i = 0; i < kRegs; ++i) {
    const int k = lane + i * 32;
    s0[i] = pack.initial_state != nullptr ? pack.initial_state[st_off + k] : 0.0f;
  }
  if (pending > 0) {
    for (int t = 0; t < pending; ++t) {
      const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, DK, d_v);
      const float delta = pending_row[o.delta + col];
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        const int k = lane + i * 32;
        s0[i] *= pending_row[o.decay + (decay_per_key_dim ? k : 0)];
        s0[i] = fmaf(pending_row[o.key + k], delta, s0[i]);
      }
    }
  }

  const bool deferred_row = IsDeferredRow(pack, p, b, seq_len);
  if (deferred_row && pack.final_state != nullptr) {
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      pack.final_state[st_off + lane + i * 32] = s0[i];
    }
  }

  float s[kRegs];
#pragma unroll
  for (int i = 0; i < kRegs; ++i) {
    s[i] = s0[i];
  }
  const bool is_tree = row_kind == tree_verify_device::TreeRowKind::kTree;

  for (int t = 0; t < seq_len; ++t) {
    const int64_t tok = tok_base + t;
    if (is_tree) {
      const int parent = pack.tree_parent_ids[tok];
      if (parent >= 0 && parent < t && parent < kMaxTreeNodes) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
          s[i] = smem_tree[parent * DK + lane + i * 32];
        }
      } else {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
          s[i] = s0[i];
        }
      }
    }

    const int64_t gi = tok * p.num_heads_v + hv;
    float kv[kRegs], qv[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      const int k = lane + i * 32;
      kv[i] = static_cast<float>(pack.key[tok * k_stride + hk * DK + k]);
      qv[i] = static_cast<float>(pack.query[tok * q_stride + hq * DK + k]);
    }

    if (p.qk_l2_norm) {
      float nq = 0.0f, nk = 0.0f;
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        nq += qv[i] * qv[i];
        nk += kv[i] * kv[i];
      }
      const float l2_eps = (p.gate_activation == GateActivation::kSigmoidDecay) ? 1e-6f : 1e-12f;
      const float rq = rsqrtf(WarpReduceK<DK>(nq) + l2_eps);
      const float rk = rsqrtf(WarpReduceK<DK>(nk) + l2_eps);
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        qv[i] *= rq;
        kv[i] *= rk;
      }
    }

    float decay_scalar = 1.0f;
    if (needs_decay && !decay_per_key_dim) {
      decay_scalar = __expf(EffectiveDecay(LoadGate<T>(pack.decay, gi, InputTypeGates), pack.a_log, pack.dt_bias, hv,
                                           p.gate_activation, p.gate_lower_bound));
    }
    float g_regs[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      if (needs_decay && decay_per_key_dim) {
        const int k = lane + i * 32;
        const float raw = LoadGate<T>(pack.decay, (tok * p.num_heads_v + hv) * DK + k, InputTypeGates);
        g_regs[i] = __expf(EffectiveDecay(raw, pack.a_log, pack.dt_bias, hv, k, DK,
                                          p.dt_bias_per_key_dim_flag != 0, p.gate_lower_bound,
                                          p.gate_activation));
        s[i] *= g_regs[i];
      } else {
        g_regs[i] = decay_scalar;
        s[i] *= decay_scalar;
      }
    }

    float r = 0.0f;
    if (needs_retrieval) {
#pragma unroll
      for (int i = 0; i < kRegs; ++i) r += s[i] * kv[i];
      r = WarpReduceK<DK>(r);
    }

    const float beta_t =
        pack.beta != nullptr ? EffectiveBeta(LoadGate<T>(pack.beta, gi, InputTypeGates), p.beta_activation) : 1.0f;
    const float vv = static_cast<float>(pack.value[tok * v_input_stride + hv * d_v + col]);
    const float delta = beta_t * (vv - r);

    if (t < capture_count) {
      float* update_decay = StateUpdateDecay(pack, p, b, t, hv, DK, d_v);
      if (decay_per_key_dim) {
        if (blockIdx.z == 0 && update_decay != nullptr) {
#pragma unroll
          for (int i = 0; i < kRegs; ++i) {
            update_decay[lane + i * 32] = g_regs[i];
          }
        }
      } else if (blockIdx.z == 0 && lane == 0 && update_decay != nullptr) {
        *update_decay = decay_scalar;
      }
      float* update_key = StateUpdateKey(pack, p, b, t, hk, DK, d_v);
      if (blockIdx.z == 0 && hv == hk * p.num_heads_v / p.num_heads_k && update_key != nullptr) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
          update_key[lane + i * 32] = kv[i];
        }
      }
      float* update_delta = StateUpdateDelta(pack, p, b, t, hv, DK, d_v);
      if (lane == 0 && update_delta != nullptr) {
        update_delta[col] = delta;
      }
    }

    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      s[i] += kv[i] * delta;
      o += s[i] * qv[i];
    }
    o = WarpReduceK<DK>(o);
    if (lane == 0) {
      pack.output[tok * v_stride + hv * d_v + col] = static_cast<T>(p.scale * o);
    }
    if (is_tree && t < kMaxTreeNodes) {
#pragma unroll
      for (int i = 0; i < kRegs; ++i) {
        smem_tree[t * DK + lane + i * 32] = s[i];
      }
      __syncwarp();
    }
  }

  if (pack.final_state != nullptr && !deferred_row) {
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      pack.final_state[st_off + lane + i * 32] = s[i];
    }
  }
}

constexpr int kTreeMaxTokens = 32;

template <typename T, int kWarps, bool InputTypeGates, bool PackedQkv>
__global__ __launch_bounds__(32 * kWarps) void GatedDeltaNetTreeDecodeQwenStagedKernel(
    VariantPack<T> pack, KernelParams p) {
  constexpr int DK = 128;
  constexpr int kDV = 128;
  constexpr int kRegs = DK / 32;
  constexpr int kColsPerCta = kWarps * kStagedColumnsPerWarp;

  __shared__ __align__(16) float s_q[kTreeMaxTokens][DK];
  __shared__ __align__(16) float s_k[kTreeMaxTokens][DK];
  __shared__ float s_v[kTreeMaxTokens][kColsPerCta];
  __shared__ float s_delta[kTreeMaxTokens][kColsPerCta];
  __shared__ float s_decay[kTreeMaxTokens];
  __shared__ float s_beta[kTreeMaxTokens];
  __shared__ int32_t s_parent[kTreeMaxTokens];

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int hq = hv * p.num_heads_q / p.num_heads_v;
  const int hk = hv * p.num_heads_k / p.num_heads_v;
  const int j = lane % kStagedLanesPerColumn;
  const int col_local = warp * kStagedColumnsPerWarp + lane / kStagedLanesPerColumn;
  const int col_base = blockIdx.z * kColsPerCta;
  const int col = col_base + col_local;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  if ((p.state_update_tail_pass || p.short_row_tail_pass) &&
      !IsRecurrentTailRow(pack, p, b, seq_len)) {
    return;
  }
  const int capture_count = CaptureCount(pack, p, b, seq_len);

  const int64_t packed_stride = (static_cast<int64_t>(p.num_heads_q) + p.num_heads_k) * DK +
                                static_cast<int64_t>(p.num_heads_v) * kDV;
  const int64_t q_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_q) * DK;
  const int64_t k_stride = PackedQkv ? packed_stride : static_cast<int64_t>(p.num_heads_k) * DK;
  const int64_t v_stride = static_cast<int64_t>(p.num_heads_v) * kDV;
  const int64_t v_input_stride = PackedQkv ? packed_stride : v_stride;
  const int64_t st_off =
      (static_cast<int64_t>(b) * p.num_heads_v + hv) * kDV * DK + static_cast<int64_t>(col) * DK;

  // Every warp classifies the same sequence, so the early return below is uniform across the CTA. See
  // GatedDeltaNetTreeDecodeWarpKernel for what a malformed tree writes.
  const tree_verify_device::TreeRowKind row_kind =
      tree_verify_device::TreeRowKindWarp(pack.tree_parent_ids, tok_base, seq_len, lane);
  if (row_kind == tree_verify_device::TreeRowKind::kInvalid) {
    const T nan_output = static_cast<T>(tree_verify_device::InvalidTreeRowOutput());
    for (int idx = tid; idx < seq_len * kColsPerCta; idx += 32 * kWarps) {
      const int t = idx / kColsPerCta;
      const int c_loc = idx - t * kColsPerCta;
      pack.output[(tok_base + t) * v_stride + hv * kDV + col_base + c_loc] = nan_output;
    }
    if (pack.final_state != nullptr && pack.final_state != pack.initial_state) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<float4*>(pack.final_state + st_off + 32 * i + 4 * j) =
            pack.initial_state != nullptr
                ? *reinterpret_cast<const float4*>(pack.initial_state + st_off + 32 * i + 4 * j)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    return;
  }

  const int pending = PendingCount(pack, p, b);
  const float* pending_row =
      pending > 0 ? pack.pending_state_update +
                        static_cast<int64_t>(b) * CapsuleOffsetsFor(p, 0, hv, hk, DK, kDV).row_width
                  : nullptr;

  float4 s0[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s0[i] = pack.initial_state != nullptr
                ? *reinterpret_cast<const float4*>(pack.initial_state + st_off + 32 * i + 4 * j)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (pending > 0) {
    for (int t = 0; t < pending; ++t) {
      const CapsuleOffsets o = CapsuleOffsetsFor(p, t, hv, hk, DK, kDV);
      const float dec = pending_row[o.decay];
      const float del = pending_row[o.delta + col];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float* kp = pending_row + o.key + 32 * i + 4 * j;
        s0[i].x = __fmaf_rn(kp[0], del, __fmul_rn(s0[i].x, dec));
        s0[i].y = __fmaf_rn(kp[1], del, __fmul_rn(s0[i].y, dec));
        s0[i].z = __fmaf_rn(kp[2], del, __fmul_rn(s0[i].z, dec));
        s0[i].w = __fmaf_rn(kp[3], del, __fmul_rn(s0[i].w, dec));
      }
    }
  }
  if (seq_len <= 0) {
    if (pack.final_state != nullptr) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<float4*>(pack.final_state + st_off + 32 * i + 4 * j) = s0[i];
      }
    }
    return;
  }
  const int run_len = min(seq_len, kTreeMaxTokens);
  const bool deferred_row = IsDeferredRow(pack, p, b, seq_len);
  if (deferred_row && pack.final_state != nullptr) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<float4*>(pack.final_state + st_off + 32 * i + 4 * j) = s0[i];
    }
  }

  const bool is_tree = row_kind == tree_verify_device::TreeRowKind::kTree;
  const float l2_eps = (p.gate_activation == GateActivation::kSigmoidDecay) ? 1e-6f : 1e-12f;

  for (int t = warp; t < run_len; t += kWarps) {
    const int64_t tok = tok_base + t;
    float kv[kRegs], qv[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      const int k = lane + i * 32;
      kv[i] = static_cast<float>(pack.key[tok * k_stride + hk * DK + k]);
      qv[i] = static_cast<float>(pack.query[tok * q_stride + hq * DK + k]);
    }
    float nq = 0.0f, nk = 0.0f;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      nq += qv[i] * qv[i];
      nk += kv[i] * kv[i];
    }
    const float rq = p.qk_l2_norm ? rsqrtf(WarpReduceK<DK>(nq) + l2_eps) : 1.0f;
    const float rk = p.qk_l2_norm ? rsqrtf(WarpReduceK<DK>(nk) + l2_eps) : 1.0f;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      s_q[t][lane + i * 32] = qv[i] * rq;
      s_k[t][lane + i * 32] = kv[i] * rk;
    }
  }
  for (int t = tid; t < run_len; t += 32 * kWarps) {
    const int64_t tok = tok_base + t;
    const int64_t gi = tok * p.num_heads_v + hv;
    s_decay[t] = pack.decay != nullptr
                     ? __expf(EffectiveDecay(LoadGate<T>(pack.decay, gi, InputTypeGates), pack.a_log,
                                             pack.dt_bias, hv, p.gate_activation, p.gate_lower_bound))
                     : 1.0f;
    s_beta[t] = pack.beta != nullptr
                    ? EffectiveBeta(LoadGate<T>(pack.beta, gi, InputTypeGates), p.beta_activation)
                    : 1.0f;
    s_parent[t] = is_tree ? pack.tree_parent_ids[tok] : (t - 1);
  }
  for (int idx = tid; idx < run_len * kColsPerCta; idx += 32 * kWarps) {
    const int t = idx / kColsPerCta;
    const int c_loc = idx - t * kColsPerCta;
    s_v[t][c_loc] = static_cast<float>(
        pack.value[(tok_base + t) * v_input_stride + hv * kDV + col_base + c_loc]);
  }
  __syncthreads();

  float4 st[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) st[i] = s0[i];
  int cur_state_node = -1;

  for (int t = 0; t < run_len; ++t) {
    const int parent = s_parent[t];
    const int target_parent = (parent >= 0 && parent < t) ? parent : -1;
    if (target_parent != cur_state_node) {
#pragma unroll
      for (int i = 0; i < 4; ++i) st[i] = s0[i];
      if (target_parent >= 0) {
        int8_t anc[kTreeMaxTokens];
        int depth = 0;
        int u = target_parent;
        while (u >= 0 && depth < kTreeMaxTokens) {
          anc[depth++] = static_cast<int8_t>(u);
          const int next_p = s_parent[u];
          u = (next_p >= 0 && next_p < u) ? next_p : -1;
        }
        for (int d = depth - 1; d >= 0; --d) {
          const int node = static_cast<int>(anc[d]);
          const float dec = s_decay[node];
          const float del = s_delta[node][col_local];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float4 kn = *reinterpret_cast<const float4*>(&s_k[node][32 * i + 4 * j]);
            st[i].x = __fmaf_rn(kn.x, del, __fmul_rn(st[i].x, dec));
            st[i].y = __fmaf_rn(kn.y, del, __fmul_rn(st[i].y, dec));
            st[i].z = __fmaf_rn(kn.z, del, __fmul_rn(st[i].z, dec));
            st[i].w = __fmaf_rn(kn.w, del, __fmul_rn(st[i].w, dec));
          }
        }
      }
    }

    float4 kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kk[i] = *reinterpret_cast<const float4*>(&s_k[t][32 * i + 4 * j]);
      qq[i] = *reinterpret_cast<const float4*>(&s_q[t][32 * i + 4 * j]);
    }
    const float decay_scalar = s_decay[t];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      st[i].x = __fmul_rn(st[i].x, decay_scalar);
      st[i].y = __fmul_rn(st[i].y, decay_scalar);
      st[i].z = __fmul_rn(st[i].z, decay_scalar);
      st[i].w = __fmul_rn(st[i].w, decay_scalar);
    }
    const float retrieved = ColumnDot8Lanes(st, kk);
    const float delta = s_beta[t] * (s_v[t][col_local] - retrieved);
    if (j == 0) {
      s_delta[t][col_local] = delta;
    }
    __syncwarp();

    if (t < capture_count) {
      float* update_decay = StateUpdateDecay(pack, p, b, t, hv, DK, kDV);
      if (blockIdx.z == 0 && warp == 0 && lane == 0 && update_decay != nullptr) {
        *update_decay = decay_scalar;
      }
      float* update_key = StateUpdateKey(pack, p, b, t, hk, DK, kDV);
      if (blockIdx.z == 0 && warp == 0 && hv == hk * p.num_heads_v / p.num_heads_k &&
          update_key != nullptr) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) update_key[lane + i * 32] = s_k[t][lane + i * 32];
      }
      float* update_delta = StateUpdateDelta(pack, p, b, t, hv, DK, kDV);
      if (j == 0 && update_delta != nullptr) update_delta[col] = delta;
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      st[i].x = __fmaf_rn(kk[i].x, delta, st[i].x);
      st[i].y = __fmaf_rn(kk[i].y, delta, st[i].y);
      st[i].z = __fmaf_rn(kk[i].z, delta, st[i].z);
      st[i].w = __fmaf_rn(kk[i].w, delta, st[i].w);
    }
    cur_state_node = t;
    const float out = ColumnDot8Lanes(st, qq);
    if (j == 0) {
      pack.output[(tok_base + t) * v_stride + hv * kDV + col] = static_cast<T>(p.scale * out);
    }
  }

  if (pack.final_state != nullptr && !deferred_row) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<float4*>(pack.final_state + st_off + 32 * i + 4 * j) = st[i];
    }
  }
}

template <typename T, bool InputTypeGates, bool PackedQkv>
Status LaunchTreeDecodeWarpSized(const Descriptor& desc, const VariantPack<T>& pack,
                                 const KernelParams& p, size_t max_shared_memory_per_block,
                                 cudaStream_t stream) {
  const bool state_aligned = reinterpret_cast<uintptr_t>(pack.initial_state) % 16 == 0 &&
                             reinterpret_cast<uintptr_t>(pack.final_state) % 16 == 0;
  // Only select the fixed-32 staged kernel when every sequence is proven to have <= kTreeMaxTokens tokens;
  // ragged batches with total_tokens > kTreeMaxTokens fall back to the uncapped warp kernel.
  const bool within_tree_max =
      pack.cu_seqlens == nullptr ? (p.uniform_len <= kTreeMaxTokens) : (p.total_tokens <= kTreeMaxTokens);
  if (desc.head_size_qk == 128 && desc.head_size_v == 128 && within_tree_max &&
      p.update_rule == UpdateRule::kGatedDelta && p.decay_per_key_dim_flag == 0 &&
      !p.state_update_tail_pass && !p.short_row_tail_pass && state_aligned) {
    constexpr int kStagedWarps = 4;
    const dim3 staged_grid(desc.batch, desc.num_heads_v,
                           desc.head_size_v / (kStagedWarps * kStagedColumnsPerWarp));
    GatedDeltaNetTreeDecodeQwenStagedKernel<T, kStagedWarps, InputTypeGates, PackedQkv>
        <<<staged_grid, dim3(32, kStagedWarps, 1), 0, stream>>>(pack, p);
    return CUDA_CALL(cudaGetLastError());
  }
  constexpr int kMaxTreeNodes = 32;
  const dim3 grid(desc.batch, desc.num_heads_v, desc.head_size_v);
  const dim3 block(32, 1, 1);
  const size_t smem = static_cast<size_t>(kMaxTreeNodes) * desc.head_size_qk * sizeof(float);
  switch (desc.head_size_qk) {
    case 64: {
      static DynamicSmemConfig smem_cfg;
      if (smem > 48 * 1024) {
        ORT_RETURN_IF_ERROR(SetMaxDynamicSmem(
            GatedDeltaNetTreeDecodeWarpKernel<T, 64, InputTypeGates, PackedQkv>,
            max_shared_memory_per_block, smem_cfg));
      }
      GatedDeltaNetTreeDecodeWarpKernel<T, 64, InputTypeGates, PackedQkv>
          <<<grid, block, smem, stream>>>(pack, p, desc.head_size_v);
      break;
    }
    case 128: {
      static DynamicSmemConfig smem_cfg;
      if (smem > 48 * 1024) {
        ORT_RETURN_IF_ERROR(SetMaxDynamicSmem(
            GatedDeltaNetTreeDecodeWarpKernel<T, 128, InputTypeGates, PackedQkv>,
            max_shared_memory_per_block, smem_cfg));
      }
      GatedDeltaNetTreeDecodeWarpKernel<T, 128, InputTypeGates, PackedQkv>
          <<<grid, block, smem, stream>>>(pack, p, desc.head_size_v);
      break;
    }
    default: {
      static DynamicSmemConfig smem_cfg;
      if (smem > 48 * 1024) {
        ORT_RETURN_IF_ERROR(SetMaxDynamicSmem(
            GatedDeltaNetTreeDecodeWarpKernel<T, 256, InputTypeGates, PackedQkv>,
            max_shared_memory_per_block, smem_cfg));
      }
      GatedDeltaNetTreeDecodeWarpKernel<T, 256, InputTypeGates, PackedQkv>
          <<<grid, block, smem, stream>>>(pack, p, desc.head_size_v);
      break;
    }
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T, bool InputTypeGates, bool PackedQkv, int Warps>
Status LaunchDecodeWarpSized(const Descriptor& desc, const VariantPack<T>& pack,
                             const KernelParams& p, cudaStream_t stream) {
  // Long rows (prefill) take the windowed engine when the plan sized its record workspace.
  static const int windowed = ParseEnvironmentVariableWithDefault<int>("ORT_GDN_WINDOWED", 1);
  const auto aligned = [](const void* ptr) { return ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
  if (windowed != 0 && pack.workspace != nullptr && WindowedRecurrentShapeOk(desc) && pack.active_rows == nullptr &&
      p.decay_per_key_dim_flag == 0 && !p.state_update_tail_pass && !p.short_row_tail_pass &&
      aligned(pack.initial_state) && aligned(pack.final_state) && aligned(pack.query) && aligned(pack.key) &&
      aligned(pack.value) && aligned(pack.workspace)) {
    // Ragged batches only bound the longest sequence by total_tokens; the kernel strides over each sequence's windows.
    const int64_t longest = pack.cu_seqlens != nullptr ? desc.total_tokens : p.uniform_len;
    const int64_t windows = (longest + kWinW - 1) / kWinW;
    const unsigned prep_x = pack.cu_seqlens != nullptr
                                ? static_cast<unsigned>(std::min<int64_t>(windows, kWindowPrepMaxBlocksX))
                                : static_cast<unsigned>(windows);
    const dim3 prep_grid(prep_x, desc.batch, (desc.num_heads_v + kWindowPrepWarps - 1) / kWindowPrepWarps);
    if (prep_grid.x > 0) {
      GatedDeltaNetWindowPrepKernel<T, InputTypeGates, PackedQkv>
          <<<prep_grid, dim3(32, kWindowPrepWarps, 1), 0, stream>>>(pack, p, desc.head_size_v);
    }
    const dim3 scan_grid(desc.batch, desc.num_heads_v,
                         desc.head_size_v / (kWindowedWarps * kWindowedColumnsPerWarp));
    GatedDeltaNetWindowScanKernel<T, kWindowedWarps, kWindowedStages, PackedQkv>
        <<<scan_grid, dim3(32, kWindowedWarps + 1, 1), 0, stream>>>(pack, p, desc.head_size_v);
    return Status::OK();
  }
  const dim3 grid(desc.batch, desc.num_heads_v,
                  (desc.head_size_v + Warps - 1) / Warps);
  const dim3 block(32, Warps, 1);
  auto reject_active_rows = [&]() -> Status {
    if (pack.active_rows != nullptr) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, NOT_IMPLEMENTED,
          "GatedDeltaNet: ep.cuda.decode_active_rows_ptr capture requires the active-row-aware staged decode kernel.");
    }
    return Status::OK();
  };
  switch (desc.head_size_qk) {
    case 64:
      ORT_RETURN_IF_ERROR(reject_active_rows());
      GatedDeltaNetDecodeWarpKernel<T, 64, Warps, InputTypeGates, PackedQkv>
          <<<grid, block, 0, stream>>>(pack, p, desc.head_size_v);
      return Status::OK();
    case 128:
      if constexpr (PackedQkv) {
        static const int specialize = ParseEnvironmentVariableWithDefault<int>("ORT_GDN_S2_SPECIALIZE", 1);
        ORT_ENFORCE(specialize == 0 || specialize == 1, "ORT_GDN_S2_SPECIALIZE must be 0 or 1.");
        if (specialize && desc.batch >= 1 && p.uniform_len >= 1 && p.uniform_len <= 8 &&
            p.total_tokens == static_cast<int64_t>(desc.batch) * p.uniform_len &&
            (desc.batch == 1 || pack.active_rows == nullptr) &&
            p.num_heads_q == 16 && p.num_heads_k == 16 && (p.num_heads_v == 48 || p.num_heads_v == 32) &&
            desc.head_size_v == 128 && pack.cu_seqlens == nullptr &&
            p.gate_activation == GateActivation::kSoftplusDecay &&
            p.beta_activation == BetaActivation::kSigmoid && p.update_rule == UpdateRule::kGatedDelta &&
            p.qk_l2_norm && p.decay_per_key_dim_flag == 0 &&
            !p.state_update_tail_pass && !p.short_row_tail_pass) {
          static const int staged = ParseEnvironmentVariableWithDefault<int>("ORT_GDN_STAGED", 1);
          // The staged kernel moves the state with 16-byte accesses.
          const bool state_aligned = reinterpret_cast<uintptr_t>(pack.initial_state) % 16 == 0 &&
                                     reinterpret_cast<uintptr_t>(pack.final_state) % 16 == 0;
          if (staged != 0 && state_aligned) {
            constexpr int kStagedWarps = 4;
            static_assert(kStagedMaxTokens >= 8, "the staged kernel must hold every token of the window");
            const dim3 staged_grid(desc.batch, desc.num_heads_v,
                                   desc.head_size_v / (kStagedWarps * kStagedColumnsPerWarp));
            if (p.num_heads_v == 32) {
              GatedDeltaNetDecodeQwenStagedKernel<T, kStagedWarps, InputTypeGates, 32>
                  <<<staged_grid, dim3(32, kStagedWarps, 1), 0, stream>>>(pack, p);
            } else {
              GatedDeltaNetDecodeQwenStagedKernel<T, kStagedWarps, InputTypeGates, 48>
                  <<<staged_grid, dim3(32, kStagedWarps, 1), 0, stream>>>(pack, p);
            }
            return Status::OK();
          }
          ORT_RETURN_IF_ERROR(reject_active_rows());
          if (desc.batch == 1 && p.num_heads_v == 48) {
            GatedDeltaNetDecodeWarpKernel<T, 128, Warps, InputTypeGates, PackedQkv, true>
                <<<grid, block, 0, stream>>>(pack, p, desc.head_size_v);
            return Status::OK();
          }
        }
      }
      ORT_RETURN_IF_ERROR(reject_active_rows());
      GatedDeltaNetDecodeWarpKernel<T, 128, Warps, InputTypeGates, PackedQkv>
          <<<grid, block, 0, stream>>>(pack, p, desc.head_size_v);
      return Status::OK();
    default:
      ORT_RETURN_IF_ERROR(reject_active_rows());
      GatedDeltaNetDecodeWarpKernel<T, 256, Warps, InputTypeGates, PackedQkv>
          <<<grid, block, 0, stream>>>(pack, p, desc.head_size_v);
      return Status::OK();
  }
}

template <typename T, bool InputTypeGates>
Status LaunchRecurrent(const Descriptor& desc, bool warp_specialized, const VariantPack<T>& pack,
                       const KernelParams& p, size_t max_shared_memory_per_block,
                       cudaStream_t stream) {
  if (warp_specialized) {
    if (pack.tree_parent_ids != nullptr) {
      if (pack.active_rows != nullptr) {
        return ORT_MAKE_STATUS(
            ONNXRUNTIME, NOT_IMPLEMENTED,
            "GatedDeltaNet: ep.cuda.decode_active_rows_ptr capture is unsupported with tree_parent_ids.");
      }
      // The warp kernel runs linear (-2) rows of any length as a plain recurrence and keeps only tree-row node
      // states (<= 32, validated) in shared memory, so it also serves a long linear row batched with a tree row.
      // The general RecurrentKernel ignores tree_parent_ids and the packed-QKV strides, so never fall through.
      if (pack.packed_qkv) {
        return LaunchTreeDecodeWarpSized<T, InputTypeGates, true>(
            desc, pack, p, max_shared_memory_per_block, stream);
      }
      return LaunchTreeDecodeWarpSized<T, InputTypeGates, false>(
          desc, pack, p, max_shared_memory_per_block, stream);
    } else {
      if (pack.packed_qkv) {
        ORT_RETURN_IF_ERROR((LaunchDecodeWarpSized<T, InputTypeGates, true, kDecodeWarps>(desc, pack, p, stream)));
      } else {
        ORT_RETURN_IF_ERROR((LaunchDecodeWarpSized<T, InputTypeGates, false, kDecodeWarps>(desc, pack, p, stream)));
      }
      return CUDA_CALL(cudaGetLastError());
    }
  }
  if (pack.active_rows != nullptr) {
    return ORT_MAKE_STATUS(
        ONNXRUNTIME, NOT_IMPLEMENTED,
        "GatedDeltaNet: ep.cuda.decode_active_rows_ptr capture requires the active-row-aware staged decode kernel.");
  }

  const size_t smem = RecurrentSmemBytes(desc.head_size_qk, desc.head_size_v);
  static DynamicSmemConfig recurrent_smem_config;
  ORT_RETURN_IF_ERROR(SetMaxDynamicSmem(
      GatedDeltaNetRecurrentKernel<T, kRecurrentThreads, InputTypeGates>,
      max_shared_memory_per_block, recurrent_smem_config));
  const dim3 grid(desc.batch, desc.num_heads_v, 1);
  GatedDeltaNetRecurrentKernel<T, kRecurrentThreads, InputTypeGates>
      <<<grid, kRecurrentThreads, smem, stream>>>(pack, p, desc.head_size_qk, desc.head_size_v);
  return CUDA_CALL(cudaGetLastError());
}

}  // namespace

template <typename T, bool InputTypeGates>
static Status LaunchGatedDeltaNetTypedGates(const Descriptor& desc, const Plan& plan, const VariantPack<T>& pack,
                                            float scale, int max_threads_per_block,
                                            size_t max_shared_memory_per_block, cudaStream_t stream) {
  KernelParams p{};
  p.total_tokens = desc.total_tokens;
  p.uniform_len = desc.batch > 0 ? desc.total_tokens / desc.batch : 0;
  p.num_heads_q = desc.num_heads_q;
  p.num_heads_k = desc.num_heads_k;
  p.num_heads_v = desc.num_heads_v;
  p.scale = scale;
  p.gate_lower_bound = desc.gate_lower_bound;
  p.gate_activation = desc.gate_activation;
  p.beta_activation = desc.beta_activation;
  p.update_rule = desc.update_rule;
  p.qk_l2_norm = desc.qk_l2_norm;
  p.state_update_capacity = desc.state_update_capacity;
  p.decay_per_key_dim_flag = desc.decay_per_key_dim ? 1 : 0;
  p.dt_bias_per_key_dim_flag = desc.dt_bias_per_key_dim ? 1 : 0;
  p.bf16_precision = desc.bf16_precision;

  if ((plan.engine == Engine::kChunkedSplit || plan.engine == Engine::kChunked) && pack.pending_count != nullptr) {
    // The chunked engines read the state once per CTA in their own layout and do not fold pending
    // transitions, so fold them into final_state first and run the engine in place from there.
    ORT_RETURN_IF_NOT(pack.final_state != nullptr, "GatedDeltaNet: pending_state_update requires final_state");
    const int threads = 256;
    const dim3 grid(desc.batch, desc.num_heads_v, (desc.head_size_v * desc.head_size_qk + threads * 4 - 1) / (threads * 4));
    GatedDeltaNetApplyPendingKernel<T><<<grid, threads, 0, stream>>>(pack, p, desc.head_size_qk, desc.head_size_v);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    VariantPack<T> folded = pack;
    folded.initial_state = pack.final_state;
    folded.pending_state_update = nullptr;
    folded.pending_count = nullptr;
    return LaunchGatedDeltaNetTypedGates<T, InputTypeGates>(desc, plan, folded, scale, max_threads_per_block,
                                                            max_shared_memory_per_block, stream);
  }

  if (plan.engine == Engine::kChunkedSplit) {
    if (pack.active_rows != nullptr) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, NOT_IMPLEMENTED,
          "GatedDeltaNet: ep.cuda.decode_active_rows_ptr capture requires the active-row-aware staged decode kernel.");
    }
    p.state_update_tail_pass = plan.state_update_tail_pass;
    p.short_row_tail_pass = plan.short_row_tail_pass;
    ORT_RETURN_IF_ERROR(LaunchGatedDeltaNetSplit<T>(desc, plan, pack, scale, stream));
    if (!plan.state_update_tail_pass && !plan.short_row_tail_pass) {
      return Status::OK();
    }
    return LaunchRecurrent<T, InputTypeGates>(desc, /*warp_specialized=*/true, pack, p,
                                              max_shared_memory_per_block, stream);
  }

  if (plan.engine == Engine::kChunked) {
    if (pack.active_rows != nullptr) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, NOT_IMPLEMENTED,
          "GatedDeltaNet: ep.cuda.decode_active_rows_ptr capture requires the active-row-aware staged decode kernel.");
    }
    // SelectPlan only routes float16 and bfloat16 here, so instantiating the mma kernels for
    // float would emit cubin that can never launch.
    if constexpr (!std::is_same_v<T, half> && !std::is_same_v<T, __nv_bfloat16>) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "GatedDeltaNet: the chunked engine requires float16 or bfloat16 input");
    } else {
      p.state_update_tail_pass = plan.state_update_tail_pass;
      p.short_row_tail_pass = plan.short_row_tail_pass;
      const int dvb = plan.v_block == 32 ? 32 : kDVB;
      const dim3 grid(desc.batch, desc.num_heads_v, desc.head_size_v / dvb);
      auto launch_chunked_dv = [&]<int DV, int BT, Bf16Precision kPrec, int DVB>() -> Status {
        static DynamicSmemConfig smem_config;
        ORT_RETURN_IF_ERROR(SetMaxDynamicSmem(
            GatedDeltaNetChunkedKernel<T, 128, DV, BT, InputTypeGates, kPrec, DVB>, plan.smem_bytes, smem_config));
        GatedDeltaNetChunkedKernel<T, 128, DV, BT, InputTypeGates, kPrec, DVB>
            <<<grid, kChunkedThreads, plan.smem_bytes, stream>>>(pack, p);
        return CUDA_CALL(cudaGetLastError());
      };
      auto launch_chunked = [&]<int BT, Bf16Precision kPrec, int DVB>() -> Status {
        if (desc.head_size_v == 64) {
          return launch_chunked_dv.template operator()<64, BT, kPrec, DVB>();
        }
        return launch_chunked_dv.template operator()<128, BT, kPrec, DVB>();
      };
      auto dispatch_prec = [&]<int BT, int DVB>() -> Status {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          if (desc.bf16_precision == Bf16Precision::kFp16) {
            return launch_chunked.template operator()<BT, Bf16Precision::kFp16, DVB>();
          }
          if (desc.bf16_precision == Bf16Precision::kBf16) {
            return launch_chunked.template operator()<BT, Bf16Precision::kBf16, DVB>();
          }
        }
        return launch_chunked.template operator()<BT, Bf16Precision::kFp32, DVB>();
      };
      // BT=32 halves the [BT x BT] and per-token tiles, which is what lets the chunked
      // engine fit devices with a 99 KB opt-in limit (SM120) instead of SM90's 227 KB.
      if (plan.chunk_size == 32) {
        if (dvb == 32) {
          ORT_RETURN_IF_ERROR((dispatch_prec.template operator()<32, 32>()));
        } else {
          ORT_RETURN_IF_ERROR((dispatch_prec.template operator()<32, 64>()));
        }
      } else {
        ORT_RETURN_IF_ERROR((dispatch_prec.template operator()<64, 64>()));
      }
      if (!plan.state_update_tail_pass && !plan.short_row_tail_pass) {
        return Status::OK();
      }

      // The rows the pass above skipped are emitted by the recurrent engine. Same stream, and
      // the two row sets are disjoint, so the merged result is deterministic.
      return LaunchRecurrent<T, InputTypeGates>(desc, /*warp_specialized=*/true, pack, p,
                                                max_shared_memory_per_block, stream);
    }
  }

  (void)max_threads_per_block;
  return LaunchRecurrent<T, InputTypeGates>(desc, plan.warp_specialized, pack, p, max_shared_memory_per_block,
                                            stream);
}

template <typename T>
Status LaunchGatedDeltaNet(const Descriptor& desc, const Plan& plan, const VariantPack<T>& pack,
                           float scale, int max_threads_per_block,
                           size_t max_shared_memory_per_block, cudaStream_t stream) {
  if (pack.gates_in_input_type) {
    return LaunchGatedDeltaNetTypedGates<T, true>(
        desc, plan, pack, scale, max_threads_per_block, max_shared_memory_per_block, stream);
  }
  return LaunchGatedDeltaNetTypedGates<T, false>(
      desc, plan, pack, scale, max_threads_per_block, max_shared_memory_per_block, stream);
}

template Status LaunchGatedDeltaNet<float>(const Descriptor&, const Plan&, const VariantPack<float>&,
                                           float, int, size_t, cudaStream_t);
template Status LaunchGatedDeltaNet<half>(const Descriptor&, const Plan&, const VariantPack<half>&,
                                          float, int, size_t, cudaStream_t);
template Status LaunchGatedDeltaNet<__nv_bfloat16>(
    const Descriptor&, const Plan&, const VariantPack<__nv_bfloat16>&, float, int, size_t,
    cudaStream_t);

}  // namespace gated_delta_net
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
