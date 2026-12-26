/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// The CUDA kernel is modified from GroupNorm plugin of TensorRT 8.5
// Modifications: heuristic channels per block; support epsilon; support skip and bias; update coding style.
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once
#include <cuda_fp16.h>
#include <type_traits>
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cu_inc/common.cuh"

using namespace onnxruntime::cuda;

namespace onnxruntime {
namespace contrib {
namespace cuda {

static inline __device__ __host__ float sigmoid(float x) {
  return 1.F / (1.F + expf(-x));
}

// Count, mean and M2 (sum of squared deviations from the mean) of a set of values. The variance is M2 / n.
// Every update and merge only adds non-negative terms to M2, so a large mean or a single outlier cannot cancel the
// variance away, unlike E[x^2] - E[x]^2.
// The mean is kept as anchor + d, where anchor is one of the values. A float mean near 1000 can only resolve 6e-5, which
// is already a visible error when the standard deviation is 0.03. d is of the order of the spread of the data, so it
// keeps full float precision relative to that spread whatever the offset is.
struct Moments {
  float n;
  float anchor;
  float d;
  float m2;
};

// Chan et al. pairwise merge of two disjoint sets.
inline __device__ Moments MergeMoments(const Moments& a, const Moments& b) {
  if (b.n == 0.F) {
    return a;
  }
  if (a.n == 0.F) {
    return b;
  }
  const float n = a.n + b.n;
  const float w = b.n * __frcp_rn(n);
  // The anchors are close to each other whenever the data is, so their difference is exact or nearly so.
  const float delta = (b.anchor - a.anchor) + (b.d - a.d);
  // a.n * w = a.n * b.n / n is at most n / 2, so delta * delta is the only factor that can overflow, and it does so only
  // when the result does too. Multiplying by a.n before w would overflow early, for example for eight zeros merged with
  // two values of 2^63, where M2 is 1.4e38 but delta * delta * 8 is not finite.
  return Moments{n, a.anchor, a.d + delta * w, a.m2 + b.m2 + (delta * delta) * (a.n * w)};
}

struct GroupSums {
  // Is it the 1st element of the group?
  int32_t flag;
  // The sum of (x - anchor).
  float sum;
  // The sum of squares of (x - anchor).
  float sum_sq;
};

struct GroupSumsOp {
  inline __device__ GroupSums operator()(GroupSums const& a, GroupSums const& b) {
    GroupSums dst;
    dst.sum = b.flag ? b.sum : (a.sum + b.sum);
    dst.sum_sq = b.flag ? b.sum_sq : (a.sum_sq + b.sum_sq);
    dst.flag = a.flag + b.flag;
    return dst;
  }
};

struct GroupStats {
  // Is it the 1st element of the group?
  int32_t flag;
  Moments moments;
};

struct GroupStatsOp {
  inline __device__ GroupStats operator()(GroupStats const& a, GroupStats const& b) {
    GroupStats dst;
    dst.moments = b.flag ? b.moments : MergeMoments(a.moments, b.moments);
    dst.flag = a.flag + b.flag;
    return dst;
  }
};

// Values behind one anchor. The sums are over (x - anchor), and float accumulation error and the loss in
// sum_sq - sum^2 / n both grow with the number of values, by about 6e-8 * n^1.5 relative to M2 when the anchor is a far
// outlier. Up to kGroupNormMaxValuesPerAnchor values per (block, group) the block takes one anchor per group and adds
// plain sums, which covers the UNet shapes. Above it (SDXL and the VAE decoder), every thread cuts its rows into chunks
// of kGroupNormRowsPerChunk with an anchor each and the chunks are merged with the Chan formula, which does not lose
// anything to a far-off anchor. A chunk is kGroupNormRowsPerChunk rows of two channels, so it holds at most
// kGroupNormMaxValuesPerAnchor values and has the same error bound as a plain block.
constexpr int32_t kGroupNormMaxValuesPerAnchor = 256;
constexpr int32_t kGroupNormRowsPerChunk = 128;

// Sums are taken on (x - anchor), where the anchor is one of the values being summed: the first one of the block's rows
// in the group, or in the chunked path the thread's first value of the chunk. Then (anchor - mean)^2 <= M2 and the
// conversion to M2 loses at most log2(n + 1) bits. An anchor shared by a whole tensor would not have this bound: with
// a corner outlier as the anchor, every other value would sit at -outlier.
//
// The anchor has to be bit-identical to the value AddSkip / AddSkipBias produce for that element, including the order
// of the additions and the FP16 rounding of every intermediate. Otherwise the anchor could be a value that is not among
// the summed ones and the cancellation bound above would not hold. These helpers mirror the order of the vector
// helpers below for every specialization; a lane of a half2 or float2 operation rounds like the scalar one.
template <typename T, int ILP>
inline __device__ T AddSkipValue(T x, T skip) {
  return x + skip;
}

template <typename T, int ILP>
inline __device__ T AddSkipBiasValue(T x, T skip, T bias) {
  return x + skip + bias;
}

// The half2 and float2 AddSkipBias helpers add in a different order than the generic one.
template <>
inline __device__ half AddSkipBiasValue<half, 2>(half x, half skip, half bias) {
  return (x + bias) + skip;
}

template <>
inline __device__ float AddSkipBiasValue<float, 2>(float x, float skip, float bias) {
  return x + (skip + bias);
}

template <typename T, int ILP>
inline __device__ float GetChunkAnchor(const T* src, const T* skip, const T* bias, int32_t ni, int32_t row,
                                       int32_t hwc, int32_t c, int32_t channel, bool broadcast_skip) {
  const int64_t offset = static_cast<int64_t>(ni) * hwc + static_cast<int64_t>(row) * c + channel;
  if (skip == nullptr) {
    return static_cast<float>(src[offset]);
  }
  const T skip_value = skip[broadcast_skip ? static_cast<int64_t>(ni) * c + channel : offset];
  if (bias == nullptr) {
    return static_cast<float>(AddSkipValue<T, ILP>(src[offset], skip_value));
  }
  return static_cast<float>(AddSkipBiasValue<T, ILP>(src[offset], skip_value, bias[channel]));
}

// Sums and sums of squares are taken on the differences to the anchor. The squares of such a difference are not finite
// when it is above 2^64, which can happen for inputs whose plain sum of squares is still finite: a difference reaches
// twice the largest magnitude, for example 2^64 for [2^63, -2^63, 0, 0] with the anchor 2^63. Scaling every difference
// down by a fixed factor would fix that but flushes the squares of small inputs (a difference of 2^-60 squared and
// scaled is below the smallest FP32 denormal), and a scale chosen from the anchor does not see a large value next to a
// zero anchor. So the first pass is unscaled, which is exact for normal data, and only a group whose sum of squares
// comes out non-finite is accumulated again with the differences scaled by kGroupNormRetryScale. The decision is one
// block-wide vote at the barrier that the kernel needs anyway, so normal inputs pay one compare.
// A scale is a power of two, and it is folded into the subtraction as fma(x, scale, -anchor * scale), which rounds like
// (x - anchor) * scale and costs no extra instruction. Sums and sums of squares are in the scaled domain until
// ToMoments() converts them back.
constexpr float kGroupNormRetryScale = 2.3283064365386963e-10F;  // 2^-32

struct ShiftScale {
  float scale;
  float shift;  // anchor * scale

  inline __device__ static ShiftScale Make(float anchor, bool retry) {
    const float scale = retry ? kGroupNormRetryScale : 1.F;
    return ShiftScale{scale, anchor * scale};
  }
  // Factors that undo the scale on the mean offset and on M2.
  inline __device__ float MeanUnscale() const { return scale == 1.F ? 1.F : 4294967296.F; }          // 2^32
  inline __device__ float M2Unscale() const { return scale == 1.F ? 1.F : 18446744073709551616.F; }  // 2^64
};

// Count, anchor, mean offset and M2 from the scaled sum and sum of squares of n values around anchor.
// M2 = sum_sq - sum^2 / n is non-negative in exact arithmetic (Cauchy-Schwarz); rounding can only push it a few ulps
// of sum_sq below zero.
inline __device__ Moments ToMoments(float n, float anchor, float scaled_sum, float scaled_sum_sq,
                                    const ShiftScale& shift) {
  const float d = scaled_sum * __frcp_rn(n);
  return Moments{n, anchor, d * shift.MeanUnscale(), fmaxf(scaled_sum_sq - scaled_sum * d, 0.F) * shift.M2Unscale()};
}

template <int ILP>
inline __device__ void AccumulateShifted(const float (&v)[ILP], ShiftScale shift, float& sum, float& sum_sq) {
#pragma unroll
  for (int i = 0; i < ILP; i++) {
    const float val = fmaf(v[i], shift.scale, -shift.shift);
    sum += val;
    sum_sq += val * val;
  }
}

inline __device__ void AccumulatePair(float a, float b, ShiftScale shift, float& sum, float& sum_sq) {
  const float x = fmaf(a, shift.scale, -shift.shift);
  const float y = fmaf(b, shift.scale, -shift.shift);
  sum += x + y;
  sum_sq += x * x + y * y;
}

template <typename T, int ILP>
inline __device__ void UpdateSum(const T* src, int64_t offset, ShiftScale shift, float& sum, float& sum_sq) {
  using VecT = onnxruntime::cuda::aligned_vector<T, ILP>;
  const VecT input_v = *reinterpret_cast<const VecT*>(src + offset);

  float vals[ILP];
#pragma unroll
  for (int i = 0; i < ILP; i++) {
    vals[i] = static_cast<float>(input_v.val[i]);
  }
  AccumulateShifted<ILP>(vals, shift, sum, sum_sq);
}

template <>
inline __device__ void UpdateSum<half, 2>(const half* src, int64_t offset, ShiftScale shift, float& sum, float& sum_sq) {
  // Fetch two channels per thread.
  __half2 h2 = *reinterpret_cast<__half2 const*>(&src[offset]);

  float2 f2 = __half22float2(h2);

  AccumulatePair(f2.x, f2.y, shift, sum, sum_sq);
}

template <>
inline __device__ void UpdateSum<float, 2>(const float* src, int64_t offset, ShiftScale shift, float& sum, float& sum_sq) {
  // Fetch two channels per thread.
  float2 f2 = *reinterpret_cast<float2 const*>(&src[offset]);

  AccumulatePair(f2.x, f2.y, shift, sum, sum_sq);
}

// Sum for SkipGroupNorm: add_out[offset] = src[offset] + skip[skip_offset] + bias[bias_offset]
template <typename T, int32_t ILP>
inline __device__ void AddSkipBias(T* add_out, const T* src, const T* skip, const T* bias,
                                   int64_t offset, int64_t skip_offset, int64_t bias_offset, ShiftScale shift, float& sum, float& sum_sq) {
  using VecT = onnxruntime::cuda::aligned_vector<T, ILP>;
  const VecT input_v = *reinterpret_cast<const VecT*>(src + offset);
  const VecT skip_v = *reinterpret_cast<const VecT*>(skip + skip_offset);
  const VecT bias_v = *reinterpret_cast<const VecT*>(bias + bias_offset);
  VecT output_v = *reinterpret_cast<VecT*>(add_out + offset);

  float vals[ILP];
#pragma unroll
  for (int i = 0; i < ILP; i++) {
    output_v.val[i] = input_v.val[i] + skip_v.val[i] + bias_v.val[i];
    vals[i] = static_cast<float>(output_v.val[i]);
  }
  AccumulateShifted<ILP>(vals, shift, sum, sum_sq);
  *(reinterpret_cast<VecT*>(add_out + offset)) = output_v;
}

template <>
inline __device__ void AddSkipBias<half, 2>(half* add_out, const half* src, const half* skip, const half* bias,
                                            int64_t offset, int64_t skip_offset, int64_t bias_offset, ShiftScale shift, float& sum, float& sum_sq) {
  // Fetch two channels per thread.
  __half2 h2 = *reinterpret_cast<__half2 const*>(&src[offset]);
  __half2 s = *reinterpret_cast<__half2 const*>(&skip[skip_offset]);
  __half2 b = *reinterpret_cast<__half2 const*>(&bias[bias_offset]);
  h2 = h2 + b;
  h2 = h2 + s;

  *reinterpret_cast<__half2*>(&add_out[offset]) = h2;

  float2 f2 = __half22float2(h2);
  AccumulatePair(f2.x, f2.y, shift, sum, sum_sq);
}

template <>
inline __device__ void AddSkipBias<float, 2>(float* add_out, const float* src, const float* skip, const float* bias,
                                             int64_t offset, int64_t skip_offset, int64_t bias_offset, ShiftScale shift, float& sum, float& sum_sq) {
  float2 f2 = *reinterpret_cast<float2 const*>(&src[offset]);
  float2 s = *reinterpret_cast<float2 const*>(&skip[skip_offset]);
  float2 b = *reinterpret_cast<float2 const*>(&bias[bias_offset]);
  f2.x += s.x + b.x;
  f2.y += s.y + b.y;

  *reinterpret_cast<float2*>(&add_out[offset]) = f2;

  AccumulatePair(f2.x, f2.y, shift, sum, sum_sq);
}

// Sum for SkipGroupNorm without bias: add_out[offset] = src[offset] + skip[skip_offset]
template <typename T, int32_t ILP>
inline __device__ void AddSkip(T* add_out, const T* src, const T* skip,
                               int64_t offset, int64_t skip_offset, ShiftScale shift, float& sum, float& sum_sq) {
  using VecT = onnxruntime::cuda::aligned_vector<T, ILP>;
  const VecT input_v = *reinterpret_cast<const VecT*>(src + offset);
  const VecT skip_v = *reinterpret_cast<const VecT*>(skip + skip_offset);
  VecT output_v = *reinterpret_cast<VecT*>(add_out + offset);

  float vals[ILP];
#pragma unroll
  for (int i = 0; i < ILP; i++) {
    output_v.val[i] = input_v.val[i] + skip_v.val[i];
    vals[i] = static_cast<float>(output_v.val[i]);
  }
  AccumulateShifted<ILP>(vals, shift, sum, sum_sq);
  *(reinterpret_cast<VecT*>(add_out + offset)) = output_v;
}

template <>
inline __device__ void AddSkip<half, 2>(half* add_out, const half* src, const half* skip,
                                        int64_t offset, int64_t skip_offset, ShiftScale shift, float& sum, float& sum_sq) {
  __half2 h2 = *reinterpret_cast<__half2 const*>(&src[offset]);
  __half2 s = *reinterpret_cast<__half2 const*>(&skip[skip_offset]);
  h2 = h2 + s;

  *reinterpret_cast<__half2*>(&add_out[offset]) = h2;

  float2 f2 = __half22float2(h2);
  AccumulatePair(f2.x, f2.y, shift, sum, sum_sq);
}

template <>
inline __device__ void AddSkip<float, 2>(float* add_out, const float* src, const float* skip,
                                         int64_t offset, int64_t skip_offset, ShiftScale shift, float& sum, float& sum_sq) {
  float2 f2 = *reinterpret_cast<float2 const*>(&src[offset]);
  float2 s = *reinterpret_cast<float2 const*>(&skip[skip_offset]);
  f2.x += s.x;
  f2.y += s.y;
  *reinterpret_cast<float2*>(&add_out[offset]) = f2;
  AccumulatePair(f2.x, f2.y, shift, sum, sum_sq);
}

// Adds the rows [row_begin, row_end) of this thread's channels to sum and sum_sq, relative to shift. For SkipGroupNorm
// it also writes add_out.
template <typename T, int32_t ILP>
inline __device__ void AccumulateRows(T* add_out, const T* src, const T* skip, const T* bias, int32_t ni, int32_t ci,
                                      int32_t c, int32_t hwc, int32_t row_begin, int32_t row_end, bool broadcast_skip,
                                      ShiftScale shift, float& sum, float& sum_sq) {
  int64_t offset = static_cast<int64_t>(ni) * hwc + static_cast<int64_t>(row_begin) * c + ci;
  if (skip != nullptr) {
    // SkipGroupNorm: skip is (n, h, w, c) or (n, 1, 1, c) or (n, c),  bias is (c), and add_out is (n, h, w, c)
    const int64_t bias_offset = static_cast<int64_t>(ci);
    if (broadcast_skip) {
      const int64_t skip_offset = static_cast<int64_t>(ni) * c + ci;

      if (bias != nullptr) {
        for (int32_t hwi = row_begin; hwi < row_end; ++hwi, offset += c) {
          AddSkipBias<T, ILP>(add_out, src, skip, bias, offset, skip_offset, bias_offset, shift, sum, sum_sq);
        }
      } else {
        for (int32_t hwi = row_begin; hwi < row_end; ++hwi, offset += c) {
          AddSkip<T, ILP>(add_out, src, skip, offset, skip_offset, shift, sum, sum_sq);
        }
      }
    } else {
      if (bias != nullptr) {
        for (int32_t hwi = row_begin; hwi < row_end; ++hwi, offset += c) {
          AddSkipBias<T, ILP>(add_out, src, skip, bias, offset, offset, bias_offset, shift, sum, sum_sq);
        }
      } else {
        for (int32_t hwi = row_begin; hwi < row_end; ++hwi, offset += c) {
          AddSkip<T, ILP>(add_out, src, skip, offset, offset, shift, sum, sum_sq);
        }
      }
    }
  } else {  // GroupNorm
    for (int32_t hwi = row_begin; hwi < row_end; ++hwi, offset += c) {
      UpdateSum<T, ILP>(src, offset, shift, sum, sum_sq);
    }
  }
}

template <typename T, int32_t THREADS_PER_BLOCK, int32_t ILP, bool kChunked>
__global__ void GroupNormNHWCSumKernel(T* skip_workspace, float4* group_partials, float4* group_stats, const T* src, const T* skip, const T* bias,
                                       int32_t channels_per_block, int32_t hw_per_block, int32_t hw, int32_t hwc, int32_t c,
                                       int32_t channels_per_group, int32_t groups, int32_t groups_per_block, bool broadcast_skip) {
  // The object in charge of doing the sums for the different blocks.
  typedef cub::BlockScan<typename std::conditional<kChunked, GroupStats, GroupSums>::type, THREADS_PER_BLOCK> BlockScan;

  // Allocate shared memory for BlockScan.
  __shared__ typename BlockScan::TempStorage temp_storage;

  // Allocate shared memory for the groups. We could reduce the amount of shared memory reserved.
  __shared__ float4 smem[THREADS_PER_BLOCK];

  // The instance in the batch.
  int32_t ni = blockIdx.z;

  // The channel loaded by that thread.
  int32_t ci = blockIdx.x * channels_per_block + threadIdx.x * ILP;

  // Every access below is for a channel of this thread, so it needs ci < c; the group anchors use the first channel of
  // the thread's group, which is not above ci.
  if (ci >= c || threadIdx.x * ILP >= channels_per_block) {
    return;
  }

  // The first activation loaded by that block.
  int32_t hw_begin = blockIdx.y * hw_per_block;
  // The last activation loaded by that block.
  int32_t hw_end = min(hw_begin + hw_per_block, hw);

  // The group index relative to the first group within the same block.
  int32_t gi = threadIdx.x * ILP / channels_per_group;
  // The channel in the group.
  int32_t cj = ci % channels_per_group;

  if constexpr (kChunked) {
    Moments thread_moments{0.F, 0.F, 0.F, 0.F};

    for (int32_t chunk_begin = hw_begin; chunk_begin < hw_end; chunk_begin += kGroupNormRowsPerChunk) {
      const int32_t chunk_end = min(chunk_begin + kGroupNormRowsPerChunk, hw_end);
      float sum = 0.F;
      float sum_sq = 0.F;
      const float anchor = GetChunkAnchor<T, ILP>(src, skip, bias, ni, chunk_begin, hwc, c, ci, broadcast_skip);
      ShiftScale shift = ShiftScale::Make(anchor, false);
      AccumulateRows<T, ILP>(skip_workspace, src, skip, bias, ni, ci, c, hwc, chunk_begin, chunk_end, broadcast_skip,
                             shift, sum, sum_sq);
      if (!isfinite(sum_sq)) {
        // Only chunks of a few rows of huge values get here. add_out is written again with the same values.
        shift = ShiftScale::Make(anchor, true);
        sum = 0.F;
        sum_sq = 0.F;
        AccumulateRows<T, ILP>(skip_workspace, src, skip, bias, ni, ci, c, hwc, chunk_begin, chunk_end, broadcast_skip,
                               shift, sum, sum_sq);
      }

      const float chunk_n = static_cast<float>((chunk_end - chunk_begin) * ILP);
      thread_moments = MergeMoments(thread_moments, ToMoments(chunk_n, anchor, sum, sum_sq, shift));
    }

    // The data for the segmented merge.
    GroupStats inp{cj == 0 ? 1 : 0, thread_moments};

    // Do the segmented scan.
    GroupStats out;
    BlockScan(temp_storage).InclusiveScan(inp, out, GroupStatsOp());

    // Store the results for the groups in shared memory (to produce coalesced stores later).
    // For each group, only the last thread of that group is picked to save the result to shared memory.
    if (cj == channels_per_group - ILP) {
      smem[gi] = make_float4(out.moments.n, out.moments.anchor, out.moments.d, out.moments.m2);
    }

    // Make sure the data is in shared memory.
    __syncthreads();
  } else {
    const int32_t group_first_channel = ci - cj;
    const float anchor = GetChunkAnchor<T, ILP>(src, skip, bias, ni, hw_begin, hwc, c, group_first_channel, broadcast_skip);
    const bool is_last_in_group = cj == channels_per_group - ILP;

    // Whether this thread's group overflowed in the unscaled pass. It is only meaningful for the last thread of a group.
    bool group_overflow = false;

    // One pass over the block's rows. The scale is a literal at both call sites, so the unscaled pass compiles to plain
    // subtractions. The first pass stores every group and returns whether any group's sum of squares is not finite. The
    // second pass stores only the groups that overflowed and marks them scaled in smem.w, so the groups that were
    // finite keep their unscaled result, which a scale of 2^-32 would flush to zero for small values.
    auto accumulate_pass = [&](const ShiftScale& shift, bool second_pass) {
      float sum = 0.F;
      float sum_sq = 0.F;
      AccumulateRows<T, ILP>(skip_workspace, src, skip, bias, ni, ci, c, hwc, hw_begin, hw_end, broadcast_skip, shift,
                             sum, sum_sq);

      // The data for the summations.
      GroupSums inp{cj == 0 ? 1 : 0, sum, sum_sq};

      // Do the segmented scan.
      GroupSums out;
      BlockScan(temp_storage).InclusiveScan(inp, out, GroupSumsOp());

      if (second_pass) {
        if (group_overflow) {
          smem[gi] = make_float4(out.sum, out.sum_sq, anchor, 1.F);
        }
        __syncthreads();
        return false;
      }

      group_overflow = is_last_in_group && !isfinite(out.sum_sq);
      if (is_last_in_group) {
        smem[gi] = make_float4(out.sum, out.sum_sq, anchor, 0.F);
      }

      // Makes sure the data is in shared memory, and tells every thread whether a group overflowed.
      return __syncthreads_or(group_overflow) != 0;
    };

    // The first pass is unscaled. If a group's sum of squares is not finite, the block accumulates again with the
    // differences scaled down (see ShiftScale) for those groups. add_out is written again with the same values.
    if (accumulate_pass(ShiftScale{1.F, anchor}, false)) {
      accumulate_pass(ShiftScale{kGroupNormRetryScale, anchor * kGroupNormRetryScale}, true);
    }
  }

  // Threads that have nothing left to do, exit.
  if (threadIdx.x >= groups_per_block) {
    return;
  }

  // The global group index.
  // Use neighboring threads for coalesced write.
  int32_t gj = blockIdx.x * groups_per_block + threadIdx.x;

  if (gj < groups) {
    float4 moments = smem[threadIdx.x];
    if constexpr (!kChunked) {
      // Turn the scaled sums into (count, anchor, mean offset from the anchor, M2).
      const Moments block = ToMoments(static_cast<float>(hw_end - hw_begin) * channels_per_group, moments.z, moments.x,
                                      moments.y, ShiftScale::Make(moments.z, moments.w != 0.F));
      moments = make_float4(block.n, block.anchor, block.d, block.m2);
    }
    const int64_t group_index = static_cast<int64_t>(ni) * groups + gj;
    if (gridDim.y == 1) {
      // One block covers all of hw, so its statistics are the final ones and no finalize kernel follows.
      group_stats[group_index] = make_float4(moments.y, moments.z, moments.w / moments.x, 0.F);
    } else {
      // Each slot has exactly one writer, so the partials need no zero-initialized workspace and no atomics.
      group_partials[group_index * gridDim.y + blockIdx.y] = moments;
    }
  }
}

// Merges the per-block partials of one (instance, group) into its anchor, mean offset from the anchor and variance.
template <int32_t THREADS_PER_BLOCK>
__global__ void GroupNormNHWCFinalizeKernel(const float4* group_partials, float4* group_stats, int32_t blocks_per_hw,
                                            int32_t groups) {
  constexpr int32_t kWarps = THREADS_PER_BLOCK / 32;
  __shared__ Moments warp_moments[kWarps];

  const int64_t index = static_cast<int64_t>(blockIdx.y) * groups + blockIdx.x;
  const float4* partials = group_partials + index * blocks_per_hw;

  // Loads are issued kBatch at a time so their latencies overlap instead of chaining through the merges.
  constexpr int32_t kBatch = 4;
  Moments acc{0.F, 0.F, 0.F, 0.F};
  for (int32_t base = 0; base < blocks_per_hw; base += THREADS_PER_BLOCK * kBatch) {
    float4 batch[kBatch];
#pragma unroll
    for (int32_t j = 0; j < kBatch; ++j) {
      const int32_t b = base + j * THREADS_PER_BLOCK + threadIdx.x;
      batch[j] = b < blocks_per_hw ? partials[b] : make_float4(0.F, 0.F, 0.F, 0.F);
    }
#pragma unroll
    for (int32_t j = 0; j < kBatch; ++j) {
      acc = MergeMoments(acc, Moments{batch[j].x, batch[j].y, batch[j].z, batch[j].w});
    }
  }

#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    const Moments other{__shfl_down_sync(0xffffffffu, acc.n, offset), __shfl_down_sync(0xffffffffu, acc.anchor, offset),
                        __shfl_down_sync(0xffffffffu, acc.d, offset), __shfl_down_sync(0xffffffffu, acc.m2, offset)};
    acc = MergeMoments(acc, other);
  }

  if ((threadIdx.x & 31) == 0) {
    warp_moments[threadIdx.x / 32] = acc;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    Moments total = warp_moments[0];
#pragma unroll
    for (int32_t w = 1; w < kWarps; ++w) {
      total = MergeMoments(total, warp_moments[w]);
    }
    group_stats[index] = make_float4(total.anchor, total.d, total.m2 / total.n, 0.F);
  }
}

template <typename T, int32_t ILP>
__device__ void computeGroupNormVec(const T* src, T* dst, int64_t offset, float anchor, float mean, float inv_std_dev,
                                    const float* gamma_v, const float* beta_v, bool silu) {
  using VecT = onnxruntime::cuda::aligned_vector<T, ILP>;
  const VecT input_v = *reinterpret_cast<const VecT*>(src + offset);
  VecT output_v;

#pragma unroll
  for (int i = 0; i < ILP; i++) {
    float val = static_cast<float>(input_v.val[i]);
    val = ((val - anchor) - mean) * inv_std_dev;
    val = gamma_v[i] * val + beta_v[i];

    if (silu) {
      val = val * sigmoid(val);
    }
    output_v.val[i] = static_cast<T>(val);
  }
  *(reinterpret_cast<VecT*>(dst + offset)) = output_v;
}

template <typename T>
__device__ void ComputeGroupNorm(const T* src, T* dst, int64_t offset, float anchor, float mean, float inv_std_dev,
                                 float2& gamma_f2, float2& beta_f2, bool silu);

template <>
__device__ void ComputeGroupNorm(const half* src, half* dst, int64_t offset, float anchor, float mean, float inv_std_dev,
                                 float2& gamma_f2, float2& beta_f2, bool silu) {
  // Fetch two channels per thread.
  __half2 h2 = *reinterpret_cast<__half2 const*>(&src[offset]);

  // Extract the two half values.
  float2 f2 = __half22float2(h2);

  // Normalize the channels.
  f2.x = ((f2.x - anchor) - mean) * inv_std_dev;
  f2.y = ((f2.y - anchor) - mean) * inv_std_dev;

  // Scale by gamma and add beta.
  f2.x = gamma_f2.x * f2.x + beta_f2.x;
  f2.y = gamma_f2.y * f2.y + beta_f2.y;

  // Apply SiLU activation if needed.
  if (silu) {
    f2.x = f2.x * sigmoid(f2.x);
    f2.y = f2.y * sigmoid(f2.y);
  }

  *reinterpret_cast<__half2*>(&dst[offset]) = __float22half2_rn(f2);
}

template <>
__device__ void ComputeGroupNorm(const float* src, float* dst, int64_t offset, float anchor, float mean, float inv_std_dev,
                                 float2& gamma_f2, float2& beta_f2, bool silu) {
  // Fetch two channels per thread.
  float2 f2 = *reinterpret_cast<float2 const*>(&src[offset]);

  // Normalize the channels.
  f2.x = ((f2.x - anchor) - mean) * inv_std_dev;
  f2.y = ((f2.y - anchor) - mean) * inv_std_dev;

  // Scale by gamma and add beta.
  f2.x = gamma_f2.x * f2.x + beta_f2.x;
  f2.y = gamma_f2.y * f2.y + beta_f2.y;

  // Apply SiLU activation if needed.
  if (silu) {
    f2.x = f2.x * sigmoid(f2.x);
    f2.y = f2.y * sigmoid(f2.y);
  }

  *reinterpret_cast<float2*>(&dst[offset]) = f2;
}

template <typename T, int32_t ILP>
__device__ void ComputeGroupNormKernel(const T* input, T* dst, int64_t offset, float anchor, float mean, float inv_std_dev,
                                       const float* gamma, const float* beta, bool use_silu, int32_t c, int32_t ci, int32_t hw_begin, int32_t hw_end) {
  using VecF = onnxruntime::cuda::aligned_vector<float, ILP>;

  const VecF gamma_v = *reinterpret_cast<const VecF*>(gamma + ci);
  const VecF beta_v = *reinterpret_cast<const VecF*>(beta + ci);
  // Iterate over the activations to compute the sums.
  for (int32_t hwi = hw_begin; hwi < hw_end; ++hwi, offset += c) {
    // Fetch ILP channels per thread.
    computeGroupNormVec<T, ILP>(input, dst, offset, anchor, mean, inv_std_dev, gamma_v.val, beta_v.val, use_silu);
  }
}

template <>
__device__ void ComputeGroupNormKernel<float, 2>(const float* input, float* dst, int64_t offset, float anchor, float mean, float inv_std_dev,
                                                 const float* gamma, const float* beta, bool use_silu, int32_t c, int32_t ci, int32_t hw_begin, int32_t hw_end) {
  // Load gamma/beta. Fetch two per thread.
  float2 gamma_f2 = *reinterpret_cast<float2 const*>(&gamma[ci]);
  float2 beta_f2 = *reinterpret_cast<float2 const*>(&beta[ci]);
  for (int32_t hwi = hw_begin; hwi < hw_end; ++hwi, offset += c) {
    ComputeGroupNorm<float>(input, dst, offset, anchor, mean, inv_std_dev, gamma_f2, beta_f2, use_silu);
  }
}

template <>
__device__ void ComputeGroupNormKernel<half, 2>(const half* input, half* dst, int64_t offset, float anchor, float mean, float inv_std_dev,
                                                const float* gamma, const float* beta, bool use_silu, int32_t c, int32_t ci, int32_t hw_begin, int32_t hw_end) {
  // Load gamma/beta. Fetch two per thread.
  float2 gamma_f2 = *reinterpret_cast<float2 const*>(&gamma[ci]);
  float2 beta_f2 = *reinterpret_cast<float2 const*>(&beta[ci]);
  for (int32_t hwi = hw_begin; hwi < hw_end; ++hwi, offset += c) {
    ComputeGroupNorm<half>(input, dst, offset, anchor, mean, inv_std_dev, gamma_f2, beta_f2, use_silu);
  }
}

template <typename T, int32_t ILP>
__global__ void GroupNormNHWCScaleKernel(T* dst, const T* src, const T* skip, const float* gamma, const float* beta,
                                         const T* skip_workspace, const float4* group_stats, float epsilon,
                                         int32_t c, int32_t channels_per_block, int32_t channels_per_group,
                                         int32_t groups, int32_t hwc,
                                         int32_t hw, int32_t hw_per_block, bool use_silu) {
  // The channel loaded by that thread.
  int32_t ci = blockIdx.x * channels_per_block + threadIdx.x * ILP;
  if (ci >= c || threadIdx.x * ILP >= channels_per_block) {
    return;
  }

  // The instance in the batch.
  int32_t ni = blockIdx.z;

  // The group that thread works on.
  int32_t gi = ci / channels_per_group;

  // Load the anchor, mean offset from the anchor and variance of the group.
  float4 group = make_float4(0.F, 0.F, 0.F, 0.F);
  if (gi < groups) {
    group = group_stats[static_cast<int64_t>(ni) * groups + gi];
  }

  float anchor = group.x;
  float mean = group.y;
  // The variance is M2 / n with M2 a sum of non-negative terms, so it needs no clamping.
  float inv_std_dev = rsqrtf(group.z + epsilon);

  int32_t hw_begin = blockIdx.y * hw_per_block;
  int32_t hw_end = min(hw_begin + hw_per_block, hw);

  const T* input = (skip != nullptr) ? skip_workspace : src;
  int64_t offset = static_cast<int64_t>(ni) * hwc + static_cast<int64_t>(hw_begin) * c + ci;
  ComputeGroupNormKernel<T, ILP>(input, dst, offset, anchor, mean, inv_std_dev, gamma, beta, use_silu, c, ci, hw_begin, hw_end);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
