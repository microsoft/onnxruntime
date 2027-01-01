// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// GatedDeltaNetMixer for a prompt chunk of bfloat16: the causal convolution, the gated delta rule and the gated RMS
// normalization of a Gated DeltaNet layer in one kernel (sm_80+).
//
// One CTA owns a value head of one sequence and walks the tokens in chunks of 16. Its warps form a pipeline through
// shared memory:
//   * a preparation warp convolves and normalizes the query and key of a chunk, convolves its values and builds the
//     within-chunk solve (the preparation of the Reg16 split engine, see gated_delta_net_reg16_impl.cuh);
//   * 16 scan warps carry 8 value columns of the recurrent state each in registers and run the chunks in order;
//   * an output warp normalizes and gates the finished rows of a chunk.
// The separate kernels write the convolved values and the recurrence output to memory in between, and the chunked
// engine needs two CTAs per head, each filling an SM.

#include "contrib_ops/cuda/bert/gated_delta_net_mixer_impl.h"

#include <cuda_bf16.h>

#include "contrib_ops/cuda/bert/gated_delta_net_impl.h"
#include "contrib_ops/cuda/bert/gated_delta_net_reg16_impl.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net_mixer {

namespace {

namespace gdn = gated_delta_net;
namespace reg16 = gated_delta_net::reg16;
using BF16 = __nv_bfloat16;

constexpr int kChunk = reg16::kCK;
constexpr int kPrepWarps = 5;              // each owns a stage of the input ring
constexpr int kScanWarps = kHeadSize / 8;  // 8 value columns each
constexpr int kOutWarps = 2;               // each owns a stage of the output ring
constexpr int kPromptThreads = (kPrepWarps + kScanWarps + kOutWarps) * 32;
constexpr int kOutStride = kHeadSize + 4;  // staggers the rows over the shared-memory banks
constexpr int kStreams = 3;                // query, key, value

struct PrepScratch {
  float lower[kChunk * kChunk];  // [r][c] is first the decay of the tokens after c up to r, then L of the solve
  float log_decay[kChunk];
  float beta[kChunk];
};

struct PromptShared {
  reg16::ScanStage<kHeadSize> in[kPrepWarps];
  float out[kOutWarps][kChunk * kOutStride];
  PrepScratch scratch[kPrepWarps];
  uint2 conv_weight[kStreams][kHeadSize];  // 4 bf16 taps per channel
  float conv_bias[kStreams][kHeadSize];
  uint64_t in_full[kPrepWarps];
  uint64_t in_empty[kPrepWarps];
  uint64_t out_full[kOutWarps];
  uint64_t out_empty[kOutWarps];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void Unpack4(uint2 u, float (&v)[4]) {
  // The upper half of a word is a bf16 value in the upper half of a float.
  v[0] = __uint_as_float(u.x << 16);
  v[1] = __uint_as_float(u.x & 0xffff0000u);
  v[2] = __uint_as_float(u.y << 16);
  v[3] = __uint_as_float(u.y & 0xffff0000u);
}

// Multiplies y by sigmoid(x) for four values. The special-function instructions have few scoreboards and a long
// latency, which dominated this kernel, so the exponentials are polynomials and the four reciprocals share one
// instruction.
__device__ __forceinline__ void MultiplyBySigmoid(const float (&x)[4], float (&y)[4]) {
  float d[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    // The denominator 1 + 2^z with z = n + f. To keep the product of four denominators finite, n counts up to 30 in it.
    // Beyond that the sigmoid is 2^-z up to a rounding error, so the rest of the power of two goes to y; it is 0 at the
    // upper limit of z. The limits also keep a NaN out of the shared reciprocal, so it goes to its own y, too.
    const float z = fminf(fmaxf(-x[c] * reg16::kLog2E, -60.0f), 157.0f);
    const float shifted = z + 12582912.0f;  // rounds to an integer in the low mantissa bits
    const float f = z - (shifted - 12582912.0f);
    const int n = __float_as_int(shifted) - 0x4B400000;
    const int in_denominator = min(n, 30);
    y[c] *= isnan(x[c]) ? x[c] : __int_as_float((127 + in_denominator - n) << 23);
    float e = 1.321867248e-03f;
    e = fmaf(e, f, 9.671697938e-03f);
    e = fmaf(e, f, 5.550892952e-02f);
    e = fmaf(e, f, 2.402223800e-01f);
    e = fmaf(e, f, 6.931468559e-01f);
    e = fmaf(e, f, 1.0f);
    d[c] = 1.0f + __uint_as_float(__float_as_uint(e) + (static_cast<uint32_t>(in_denominator) << 23));
  }
  const float d01 = d[0] * d[1];
  const float d23 = d[2] * d[3];
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d01 * d23));
  const float r01 = r * d23;
  const float r23 = r * d01;
  y[0] *= r01 * d[1];
  y[1] *= r01 * d[0];
  y[2] *= r23 * d[3];
  y[3] *= r23 * d[2];
}

// The rows of a chunk go through the warps in groups, which overlaps the latencies of their reductions. The loops over
// the groups and streams stay rolled: the warps run different code, and unrolled it overflows the instruction caches.
constexpr int kRowGroup = 4;

__device__ __forceinline__ void WarpSums(float (&v)[kRowGroup]) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int i = 0; i < kRowGroup; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], off);
  }
}

// Where a head's channels of a stream start in the rows of `projected`, which are also the convolution channels.
__device__ __forceinline__ int StreamChannel(const Params<BF16>& p, int stream, int hk, int hv) {
  const int key_width = p.num_heads_qk * kHeadSize;
  return stream == 0 ? hk * kHeadSize : stream == 1 ? key_width + hk * kHeadSize
                                                    : 2 * key_width + hv * kHeadSize;
}

__device__ __forceinline__ int64_t UpdateRowOffset(const Params<BF16>& p, int b) {
  return b * static_cast<int64_t>(p.capacity) *
         (p.num_heads_v + (p.num_heads_qk + p.num_heads_v) * static_cast<int64_t>(kHeadSize));
}

// The convolution history of the next call and the compact convolution state update of the head's channels.
__device__ __forceinline__ void StoreConvState(const Params<BF16>& p, int b, int hk, int hv, bool owns_key, int lane) {
  const int64_t conv_channels = (2 * p.num_heads_qk + p.num_heads_v) * static_cast<int64_t>(kHeadSize);
  const BF16* rows = p.projected + static_cast<int64_t>(b) * p.seq_len * p.projected_stride;
  for (int stream = owns_key ? 0 : 2; stream < kStreams; ++stream) {
    const int channel = StreamChannel(p, stream, hk, hv) + lane * 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      BF16* present = p.present_conv + (b * conv_channels + channel + c) * p.state_length;
      for (int i = 0; i < p.state_length; ++i) {
        present[i] = rows[static_cast<int64_t>(p.seq_len - p.state_length + i) * p.projected_stride + channel + c];
      }
    }
    if (p.conv_update != nullptr) {
      for (int t = 0; t < p.capacity; ++t) {
        *reinterpret_cast<uint2*>(p.conv_update + (static_cast<int64_t>(b) * p.capacity + t) * conv_channels +
                                  channel) = *reinterpret_cast<const uint2*>(rows + t * p.projected_stride + channel);
      }
    }
  }
}

__device__ __forceinline__ BF16* StreamTile(reg16::ScanStage<kHeadSize>& st, int stream) {
  return stream == 0 ? st.qk.q : stream == 1 ? st.qk.k
                                             : st.value;
}

__device__ __forceinline__ int TileIndex(int stream, int row, int column) {
  return stream < 2 ? reg16::VectorIndex(row, column) : reg16::ValueIndex<kHeadSize>(row, column);
}

// Starts the copies of a chunk's raw channels into the tiles that will hold their convolutions, one group per stream.
__device__ __forceinline__ void LoadChunk(const Params<BF16>& p, reg16::ScanStage<kHeadSize>& st, int b, int hk, int hv,
                                          int chunk0, int lane) {
  const BF16* rows = p.projected + (static_cast<int64_t>(b) * p.seq_len + chunk0) * p.projected_stride;
  const int column = (lane & 15) * 8;
#pragma unroll
  for (int stream = 0; stream < kStreams; ++stream) {
    const BF16* source = rows + StreamChannel(p, stream, hk, hv) + column;
    BF16* tile = StreamTile(st, stream);
#pragma unroll
    for (int i = 0; i < kChunk / 2; ++i) {
      const int r = i * 2 + (lane >> 4);
      const bool live = chunk0 + r < p.seq_len;
      reg16::CpAsync16(tile + TileIndex(stream, r, column), source + (live ? r : 0) * p.projected_stride,
                       live ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
}

// Convolves a stream of a chunk in its tile: lane l owns channels 4l..4l+3. The query and key rows are L2-normalized.
__device__ __forceinline__ void PrepareStream(const Params<BF16>& p, PromptShared& sm, int slot, int b, int stream,
                                              int channel, int chunk0, int captured, float* key_update, int lane) {
  uint2 x[kKernelSize - 1];
  if (chunk0 > 0) {
    const BF16* rows =
        p.projected + (static_cast<int64_t>(b) * p.seq_len + chunk0) * p.projected_stride + channel + lane * 4;
#pragma unroll
    for (int i = 0; i < kKernelSize - 1; ++i) {
      x[i] = *reinterpret_cast<const uint2*>(rows + (i - (kKernelSize - 1)) * p.projected_stride);
    }
  } else {
    const int64_t conv_channels = (2 * p.num_heads_qk + p.num_heads_v) * static_cast<int64_t>(kHeadSize);
    const BF16* past = p.past_conv + (b * conv_channels + channel + lane * 4) * p.state_length + p.state_length;
#pragma unroll
    for (int i = 0; i < kKernelSize - 1; ++i) {
      uint32_t h[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) h[c] = __bfloat16_as_ushort(past[c * p.state_length - (kKernelSize - 1) + i]);
      x[i] = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
    }
  }

  float w[4][kKernelSize];
  float bias[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    Unpack4(sm.conv_weight[stream][lane * 4 + c], w[c]);
    bias[c] = sm.conv_bias[stream][lane * 4 + c];
  }
  BF16* tile = StreamTile(sm.in[slot], stream);
  float v[kKernelSize - 1 + kRowGroup][4];
#pragma unroll
  for (int i = 0; i < kKernelSize - 1; ++i) Unpack4(x[i], v[i]);
  if (stream == 0) {
    asm volatile("cp.async.wait_group 2;" ::: "memory");
  } else if (stream == 1) {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  } else {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
  }
  __syncwarp();
#pragma unroll 1
  for (int r0 = 0; r0 < kChunk; r0 += kRowGroup) {
    float y[kRowGroup][4];
#pragma unroll
    for (int i = 0; i < kRowGroup; ++i) {
      Unpack4(*reinterpret_cast<const uint2*>(tile + TileIndex(stream, r0 + i, lane * 4)), v[kKernelSize - 1 + i]);
      const bool live = chunk0 + r0 + i < p.seq_len;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float sum = bias[c];
#pragma unroll
        for (int tap = 0; tap < kKernelSize; ++tap) sum = fmaf(v[i + tap][c], w[c][tap], sum);
        y[i][c] = live ? sum : 0.0f;
      }
      const float sums[4] = {y[i][0], y[i][1], y[i][2], y[i][3]};
      MultiplyBySigmoid(sums, y[i]);
    }
#pragma unroll
    for (int i = 0; i < kKernelSize - 1; ++i) {
#pragma unroll
      for (int c = 0; c < 4; ++c) v[i][c] = v[kRowGroup + i][c];
    }
    if (stream < 2) {
      float sums[kRowGroup];
#pragma unroll
      for (int i = 0; i < kRowGroup; ++i) {
        sums[i] = y[i][0] * y[i][0] + y[i][1] * y[i][1] + y[i][2] * y[i][2] + y[i][3] * y[i][3];
      }
      WarpSums(sums);
#pragma unroll
      for (int i = 0; i < kRowGroup; ++i) {
        const float inv_norm = rsqrtf(sums[i] + 1e-12f);
#pragma unroll
        for (int c = 0; c < 4; ++c) y[i][c] *= inv_norm;
      }
    }
#pragma unroll
    for (int i = 0; i < kRowGroup; ++i) {
      const int r = r0 + i;
      *reinterpret_cast<uint2*>(tile + TileIndex(stream, r, lane * 4)) =
          make_uint2(reg16::PackBf16x2(y[i][0], y[i][1]), reg16::PackBf16x2(y[i][2], y[i][3]));
      if (stream == 1 && key_update != nullptr && r < captured) {
        *reinterpret_cast<float4*>(key_update + static_cast<int64_t>(r) * p.num_heads_qk * kHeadSize + lane * 4) =
            make_float4(y[i][0], y[i][1], y[i][2], y[i][3]);
      }
    }
  }
}

// The decays of a chunk and (I + L)^-1 diag(beta), the within-chunk solve, from its query and key tiles.
__device__ __forceinline__ void PrepareControl(const Params<BF16>& p, reg16::ScanStage<kHeadSize>& st,
                                               PrepScratch& scratch, int b, int hv, int chunk0, float* decay_update,
                                               int captured, int lane) {
  constexpr uint32_t kAll = 0xffffffffu;
  float log_decay = 0.0f;
  float beta = 0.0f;
  const int t = chunk0 + lane;
  if (lane < kChunk && t < p.seq_len) {
    const int64_t token = static_cast<int64_t>(b) * p.seq_len + t;
    log_decay = gdn::EffectiveDecay(gdn::LoadGate<BF16>(p.decay, token * p.decay_stride + hv, p.gates_in_input_type),
                                    p.a_log, p.dt_bias, hv, gdn::GateActivation::kSoftplusDecay, 0.0f);
    beta = gdn::EffectiveBeta(gdn::LoadGate<BF16>(p.beta, token * p.beta_stride + hv, p.gates_in_input_type),
                              gdn::BetaActivation::kSigmoid);
    if (decay_update != nullptr && lane < captured) {
      decay_update[static_cast<int64_t>(lane) * p.num_heads_v] = reg16::FastEx2(log_decay * reg16::kLog2E);
    }
  }
  reg16::ControlTile& ctl = st.control;
  if (lane < kChunk) {
    scratch.log_decay[lane] = log_decay;
    scratch.beta[lane] = beta;
    if (lane < 4) ctl.head[lane] = lane == 0 ? reg16::FastEx2(log_decay * reg16::kLog2E) : 0.0f;
  }
  __syncwarp();

  // Lane c adds up the steps after token c. A difference of prefix sums would lose the small steps after a large one.
  if (lane < kChunk) {
    float sum = 0.0f;
    float decay = 1.0f;
#pragma unroll
    for (int r = 0; r < kChunk; ++r) {
      if (r > lane) sum += scratch.log_decay[r];
      decay = reg16::FastEx2(sum * reg16::kLog2E);
      scratch.lower[r * kChunk + lane] = decay;
      if (lane == 0) ctl.prefix[r] = decay;
    }
    ctl.suffix[lane] = decay;
  }
  __syncwarp();

  // The product of the keys replaces the decays, so it goes last.
#pragma unroll
  for (int product = 0; product < 2; ++product) {
    const BF16* a = product == 0 ? st.qk.q : st.qk.k;
    float acc[2][4] = {};
#pragma unroll
    for (int off = 0; off < kHeadSize; off += 16) {
      uint32_t af[4];
      reg16::LoadBf16A(a, off, lane, af);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        uint32_t bf[2];
        reg16::LdsmX2(bf[0], bf[1],
                      reg16::SmemAddr(st.qk.k + reg16::VectorIndex(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
        reg16::MmaBf16(acc[n], af[0], af[1], af[2], af[3], bf[0], bf[1]);
      }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = (lane >> 2) + (i >> 1) * 8;
        const int c = n * 8 + (lane & 3) * 2 + (i & 1);
        float& entry = scratch.lower[r * kChunk + c];
        if (product == 0) {
          ctl.mqk[reg16::FragmentIndex(r, c)] = r >= c ? acc[n][i] * entry : 0.0f;
        } else {
          entry = r > c ? scratch.beta[r] * acc[n][i] * entry : 0.0f;
        }
      }
    }
  }
  __syncwarp();

  // Exact forward substitution: lane c owns column c of the inverse.
  const int column = lane & (kChunk - 1);
  const float column_beta = scratch.beta[column];
  float solve[kChunk];
  float sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kChunk; ++r) {
    float v = r == column ? 1.0f : 0.0f;
#pragma unroll
    for (int j = 0; j < r; ++j) v = fmaf(-scratch.lower[r * kChunk + j], solve[j], v);
    solve[r] = v;
    sum += fabsf(v);
    if (lane < kChunk) ctl.solve[reg16::FragmentIndex(r, column)] = v * column_beta;
  }
  sum = lane < kChunk ? sum * fabsf(column_beta) : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(kAll, sum, o);
  if (lane == 0) ctl.head[1] = isfinite(sum) ? sum : INFINITY;
  if (!isfinite(sum)) {
#pragma unroll 1
    for (int r = 0; r < kChunk; ++r) {
      bool non_finite = false;
      if (lane < kChunk) {
        float& entry = ctl.solve[reg16::FragmentIndex(r, column)];
        if (r < column) {
          entry = 0.0f;
        } else {
          non_finite = !isfinite(entry);
        }
      }
      const bool row_bad = __any_sync(kAll, non_finite);
      if (lane == 0 && row_bad) {
        ctl.prefix[r] = NAN;
      }
    }
  }
}

// ScanDeltas for a chunk that the common path leaves. The state is in local memory meanwhile, because the compiler
// would otherwise spill values of the common path to make room for the FP64 sums.
__device__ __forceinline__ void ScanSpecialChunk(float (&state)[kHeadSize / 16][4],
                                                 const reg16::ScanStage<kHeadSize>& stage, int column, int lane,
                                                 float (&out)[4], float (&delta)[4]) {
  volatile float saved[kHeadSize / 16][4];
#pragma unroll
  for (int i = 0; i < kHeadSize / 4; ++i) saved[i / 4][i % 4] = state[i / 4][i % 4];
  reg16::ScanDeltas<true>(saved, stage, column, lane, out, delta);
#pragma unroll
  for (int i = 0; i < kHeadSize / 4; ++i) state[i / 4][i % 4] = saved[i / 4][i % 4];
}

template <bool kSilu>
__device__ __forceinline__ void NormalizeChunk(const Params<BF16>& p, PromptShared& sm, int slot, int b, int head,
                                               int chunk, const float (&weight)[4], int lane) {
  const int chunk0 = chunk * kChunk;
  const int64_t token0 = static_cast<int64_t>(b) * p.seq_len + chunk0;
  uint2 z[kChunk];
#pragma unroll
  for (int r = 0; r < kChunk; ++r) {
    z[r] = make_uint2(0u, 0u);
    if (chunk0 + r < p.seq_len) {
      z[r] = *reinterpret_cast<const uint2*>(p.z + (token0 + r) * p.z_stride + head * kHeadSize + lane * 4);
    }
  }
  reg16::MbarWait(&sm.out_full[slot], (chunk / kOutWarps) & 1);
#pragma unroll 1
  for (int r0 = 0; r0 < kChunk; r0 += kRowGroup) {
    float4 x[kRowGroup];
    float sums[kRowGroup];
#pragma unroll
    for (int i = 0; i < kRowGroup; ++i) {
      x[i] = *reinterpret_cast<const float4*>(sm.out[slot] + (r0 + i) * kOutStride + lane * 4);
      sums[i] = (x[i].x * x[i].x + x[i].y * x[i].y) + (x[i].z * x[i].z + x[i].w * x[i].w);
    }
    WarpSums(sums);
#pragma unroll
    for (int i = 0; i < kRowGroup; ++i) {
      const float inv_rms = rsqrtf(sums[i] * (1.0f / kHeadSize) + p.epsilon);
      const float row[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
      float gate[4];
      Unpack4(z[r0 + i], gate);
      float y[4];
      // |row * inv_rms| is at most sqrt(kHeadSize) < 16. With the sigmoid factor first, and the scale for the SiLU gate, no
      // product overflows unless the result does.
      constexpr float kScale = kSilu ? 16.0f : 1.0f;
#pragma unroll
      for (int c = 0; c < 4; ++c) y[c] = row[c] * (inv_rms * (1.0f / kScale));
      MultiplyBySigmoid(gate, y);
#pragma unroll
      for (int c = 0; c < 4; ++c) y[c] = y[c] * (kSilu ? gate[c] : 1.0f) * weight[c] * kScale;
      if (chunk0 + r0 + i < p.seq_len) {
        *reinterpret_cast<uint2*>(p.output + ((token0 + r0 + i) * p.num_heads_v + head) * kHeadSize + lane * 4) =
            make_uint2(reg16::PackBf16x2(y[0], y[1]), reg16::PackBf16x2(y[2], y[3]));
      }
    }
  }
  __syncwarp();
  if (lane == 0) reg16::MbarArrive(&sm.out_empty[slot]);
}
#endif

template <bool kSilu>
__global__ void __launch_bounds__(kPromptThreads, 1) GatedDeltaNetMixerPromptKernel(Params<BF16> p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<PromptShared*>(smem_raw);
  const int hv = blockIdx.x;
  const int b = blockIdx.y;
  const int group_size = p.num_heads_v / p.num_heads_qk;
  const int hk = hv / group_size;
  const bool owns_key = hv == hk * group_size;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int chunks = (p.seq_len + kChunk - 1) / kChunk;
  const int captured =
      p.capture_count != nullptr && p.state_update != nullptr ? max(0, min(p.capture_count[b], p.capacity)) : 0;
  float* update = captured > 0 ? p.state_update + UpdateRowOffset(p, b) : nullptr;

  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < kPrepWarps; ++i) {
      reg16::MbarInit(&sm.in_full[i], 32);
      reg16::MbarInit(&sm.in_empty[i], kScanWarps);
    }
#pragma unroll
    for (int i = 0; i < kOutWarps; ++i) {
      reg16::MbarInit(&sm.out_full[i], kScanWarps);
      reg16::MbarInit(&sm.out_empty[i], 1);
    }
  }
  if (threadIdx.x < kStreams * kHeadSize) {
    const int stream = threadIdx.x / kHeadSize;
    const int c = threadIdx.x % kHeadSize;
    const int channel = StreamChannel(p, stream, hk, hv) + c;
    const BF16* w = p.conv_weight + static_cast<int64_t>(channel) * kKernelSize;
    uint32_t bits[kKernelSize];
#pragma unroll
    for (int tap = 0; tap < kKernelSize; ++tap) bits[tap] = __bfloat16_as_ushort(w[tap]);
    sm.conv_weight[stream][c] = make_uint2(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16));
    sm.conv_bias[stream][c] = p.conv_bias == nullptr ? 0.0f : __bfloat162float(p.conv_bias[channel]);
  }
  __syncthreads();

  if (warp < kPrepWarps) {
    const int slot = warp;
    for (int chunk = warp; chunk < chunks; chunk += kPrepWarps) {
      const int turn = chunk / kPrepWarps;
      if (turn > 0) reg16::MbarWait(&sm.in_empty[slot], (turn - 1) & 1);
      const bool captures = chunk == 0 && captured > 0;
      float* key_update =
          captures && owns_key ? update + static_cast<int64_t>(p.capacity) * p.num_heads_v + hk * kHeadSize : nullptr;
      LoadChunk(p, sm.in[slot], b, hk, hv, chunk * kChunk, lane);
#pragma unroll 1
      for (int stream = 0; stream < kStreams; ++stream) {
        PrepareStream(p, sm, slot, b, stream, StreamChannel(p, stream, hk, hv), chunk * kChunk, captured,
                      stream == 1 ? key_update : nullptr, lane);
      }
      PrepareControl(p, sm.in[slot], sm.scratch[slot], b, hv, chunk * kChunk, captures ? update + hv : nullptr,
                     captured, lane);
      reg16::MbarArrive(&sm.in_full[slot]);
      if (chunk == 0) StoreConvState(p, b, hk, hv, owns_key, lane);
    }
    return;
  }

  if (warp >= kPrepWarps + kScanWarps) {
    const int slot = warp - kPrepWarps - kScanWarps;
    const int head = p.transpose_heads ? (hv - hk * group_size) * p.num_heads_qk + hk : hv;
    float weight[4];
    Unpack4(*reinterpret_cast<const uint2*>(p.norm_weight + lane * 4), weight);
    for (int chunk = slot; chunk < chunks; chunk += kOutWarps) {
      NormalizeChunk<kSilu>(p, sm, slot, b, head, chunk, weight, lane);
    }
    return;
  }

  // The accumulator layout of the scan: rows g and g + 8 (of a chunk, or of 16 keys) of a column pair.
  const int g = lane >> 2;
  const int column = (warp - kPrepWarps) * 8 + (lane & 3) * 2;
  const int64_t state0 =
      ((static_cast<int64_t>(b) * p.num_heads_v + hv) * kHeadSize + column) * kHeadSize;
  float state[kHeadSize / 16][4];
#pragma unroll
  for (int m = 0; m < kHeadSize / 16; ++m) {
    const float* s = p.past_state + state0 + m * 16 + g;
    state[m][0] = s[0];
    state[m][1] = s[kHeadSize];
    state[m][2] = s[8];
    state[m][3] = s[kHeadSize + 8];
  }
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const int slot = chunk % kPrepWarps;
    const int out_slot = chunk % kOutWarps;
    const reg16::ScanStage<kHeadSize>& st = sm.in[slot];
    reg16::MbarWait(&sm.in_full[slot], (chunk / kPrepWarps) & 1);
    float out[4];
    float delta[4];
    if (!reg16::ScanDeltas<false>(state, st, column, lane, out, delta)) {
      ScanSpecialChunk(state, st, column, lane, out, delta);
    }
    reg16::ScanUpdateState(state, st, delta, lane);
    __syncwarp();
    if (lane == 0) reg16::MbarArrive(&sm.in_empty[slot]);

    if (chunk == 0 && update != nullptr) {
      float* update_delta = update + static_cast<int64_t>(p.capacity) * (p.num_heads_v + p.num_heads_qk * kHeadSize) +
                            hv * kHeadSize + column;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = g + i * 8;
        if (r < captured) {
          *reinterpret_cast<float2*>(update_delta + static_cast<int64_t>(r) * p.num_heads_v * kHeadSize) =
              make_float2(delta[2 * i], delta[2 * i + 1]);
        }
      }
    }

    if (chunk >= kOutWarps) reg16::MbarWait(&sm.out_empty[out_slot], (chunk / kOutWarps - 1) & 1);
    *reinterpret_cast<float2*>(sm.out[out_slot] + g * kOutStride + column) =
        make_float2(out[0] * p.scale, out[1] * p.scale);
    *reinterpret_cast<float2*>(sm.out[out_slot] + (g + 8) * kOutStride + column) =
        make_float2(out[2] * p.scale, out[3] * p.scale);
    __syncwarp();
    if (lane == 0) reg16::MbarArrive(&sm.out_full[out_slot]);
  }
#pragma unroll
  for (int m = 0; m < kHeadSize / 16; ++m) {
    float* s = p.present_state + state0 + m * 16 + g;
    s[0] = state[m][0];
    s[kHeadSize] = state[m][1];
    s[8] = state[m][2];
    s[kHeadSize + 8] = state[m][3];
  }
#endif
}

}  // namespace

bool SupportsPromptKernel(int sm_major, size_t max_shared_memory_per_block, int batch, int seq_len, int num_heads_qk,
                          int num_heads_v, int head_size_qk, int head_size_v, int kernel_size, int state_length,
                          int capacity) {
  if (!(sm_major >= 8 && sizeof(PromptShared) <= max_shared_memory_per_block && batch > 0 && batch <= 65535 &&
        seq_len >= gdn::kChunkedMinTokens && num_heads_qk > 0 && num_heads_v % num_heads_qk == 0 &&
        head_size_qk == kHeadSize && head_size_v == kHeadSize && kernel_size == kKernelSize &&
        state_length >= kKernelSize - 1 && state_length <= kMaxStateLength && capacity <= kChunk)) {
    return false;
  }
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  return sm80_image.Get([](int /*device*/) {
    return onnxruntime::cuda::KernelImagesAtLeast(80, GatedDeltaNetMixerPromptKernel<true>,
                                                  GatedDeltaNetMixerPromptKernel<false>);
  });
}

template <bool kSilu>
static Status LaunchPrompt(const Params<BF16>& p, cudaStream_t stream) {
  static gdn::DynamicSmemConfig smem_config;
  ORT_RETURN_IF_ERROR(gdn::SetMaxDynamicSmem(GatedDeltaNetMixerPromptKernel<kSilu>, sizeof(PromptShared), smem_config));
  const dim3 grid(static_cast<unsigned int>(p.num_heads_v), static_cast<unsigned int>(p.batch));
  GatedDeltaNetMixerPromptKernel<kSilu><<<grid, kPromptThreads, sizeof(PromptShared), stream>>>(p);
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchGatedDeltaNetMixerPrompt(const Params<__nv_bfloat16>& p, cudaStream_t stream) {
  return p.silu_gate ? LaunchPrompt<true>(p, stream) : LaunchPrompt<false>(p, stream);
}

}  // namespace gated_delta_net_mixer
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
