// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// DraftCandidateScores in two kernels: the top-k of slices of the logits, a block per slice, and a kernel with a block
// per draft that merges them, looks up the codebooks and multiplies them on tensor cores.
//
// A decode step runs these kernels once, between gigabytes of weights that replace the contents of the L2 cache. The
// kernels therefore fetch their instructions from device memory, which takes longer than running them. So the code is
// short, and a block runs it twice: first while it waits for the kernel in front of it, without storing anything.

#include "contrib_ops/cuda/math/draft_candidate_scores_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace draft_scores {

namespace {

using onnxruntime::cuda::GridLaunchDependents;
using onnxruntime::cuda::GridWait;

// The logits are compared as unsigned integers: the bits of a value in the order of the values above its negated
// position, so that of equal values the first one is the largest. 0 stands for no value.
__device__ __forceinline__ uint32_t OrderKey(uint32_t bits) {
  if ((bits & 0x7fffu) == 0) bits = 0;  // -0 equals 0
  return (bits & 0x8000u) ? (~bits & 0xffffu) : (bits | 0x8000u);
}

template <typename T>
__device__ __forceinline__ float ValueOf(uint32_t key) {
  const uint16_t bits = static_cast<uint16_t>((key & 0x8000u) ? key ^ 0x8000u : ~key);
  return static_cast<float>(*reinterpret_cast<const T*>(&bits));
}

// Sorts one value per lane into descending order.
__device__ __forceinline__ uint32_t SortWarp(uint32_t v) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll 1
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll 1
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint32_t p = __shfl_xor_sync(0xffffffffu, v, j);
      v = ((lane & j) == 0) == ((lane & k) == 0) ? max(v, p) : min(v, p);
    }
  }
  return v;
}

// The 32 largest of two descending sequences.
__device__ __forceinline__ uint32_t MergeWarps(uint32_t a, uint32_t b) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  uint32_t m = max(a, __shfl_xor_sync(0xffffffffu, b, 31));
#pragma unroll 1
  for (int j = 16; j > 0; j >>= 1) {
    const uint32_t p = __shfl_xor_sync(0xffffffffu, m, j);
    m = (lane & j) == 0 ? max(m, p) : min(m, p);
  }
  return m;
}

// Merges the descending sequences of `warps` consecutive warps into the one of the first.
__device__ __forceinline__ uint32_t MergeBlock(uint32_t v, uint32_t (&shared)[kThreads], int warps) {
  const int tid = static_cast<int>(threadIdx.x);
#pragma unroll 1
  for (int step = 1; step < warps; step <<= 1) {
    shared[tid] = v;
    __syncthreads();
    if (((tid >> 5) & (2 * step - 1)) == 0) v = MergeWarps(v, shared[tid + step * 32]);
    __syncthreads();
  }
  return v;
}

template <typename T>
__global__ void __launch_bounds__(kThreads, 2) DraftTopKKernel(Args<T> a) {
  constexpr int kPerThread = kSlice / kThreads;
  __shared__ uint32_t shared[kThreads];
  __shared__ uint32_t hits[kThreads];
  __shared__ uint32_t shared_threshold;
  __shared__ int hit_count;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t slice = blockIdx.x;
  const uint16_t* logits = reinterpret_cast<const uint16_t*>(a.logits) + blockIdx.y * a.vocab + slice * kSlice;
  const int64_t left = a.vocab - slice * kSlice;
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      // In this order the next kernel starts only when everything before this one has finished.
      GridWait();
      GridLaunchDependents();
    }
    // A thread takes consecutive elements, so its loads are one request.
    uint32_t value[kPerThread];
    uint32_t best = 0;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int at = tid * kPerThread + i;
      value[i] = at < left ? logits[at] : 0u;
    }
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int at = tid * kPerThread + i;
      value[i] = at < left ? (OrderKey(value[i]) << 12) | static_cast<uint32_t>(kSlice - 1 - at) : 0u;
      best = max(best, value[i]);
    }
    // The k-th largest of the threads' maxima bounds that of the slice from below. Few elements are above the bound.
    // When they are too many to keep, those that were kept raise the bound.
    bool complete = false;
#pragma unroll 1
    while (true) {
      best = MergeBlock(SortWarp(best), shared, kWarps);
      if (complete) break;
      if (tid == 0) hit_count = 0;
      if (tid == a.top_k - 1) shared_threshold = best > 0 ? best - 1 : 0;
      __syncthreads();
      const uint32_t threshold = shared_threshold;
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) {
        if (value[i] > threshold) {
          const int slot = atomicAdd(&hit_count, 1);
          if (slot < kThreads) hits[slot] = value[i];
        }
      }
      __syncthreads();
      complete = hit_count <= kThreads;
      best = tid < hit_count ? hits[tid] : 0u;
      __syncthreads();
    }
    if (pass == 1 && tid < a.top_k) {
      a.partial[(static_cast<int64_t>(blockIdx.y) * a.slices + slice) * a.top_k + tid] = best;
    }
  }
}

template <typename T>
struct alignas(4) Pair {
  T v[2];
};

template <typename T>
__device__ __forceinline__ Pair<T> Unpack(uint32_t bits) {
  return *reinterpret_cast<const Pair<T>*>(&bits);
}

template <typename T>
__device__ __forceinline__ uint32_t Pack(T a, T b) {
  const Pair<T> pair{{a, b}};
  return *reinterpret_cast<const uint32_t*>(&pair);
}

// Two elements at an address that is a multiple of 4 bytes, which the operator checks.
template <typename T>
__device__ __forceinline__ uint32_t LoadPair(const T* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}

// d += a * b with a [16 rows, 16] and b [16, 8 columns]. Lane 4 * g + t has rows g and g + 8 of a and the columns 2t
// and 2t + 1 of d, and the elements 2t, 2t + 1, 2t + 8 and 2t + 9 of the sum; for b it has the column g.
template <typename T>
__device__ __forceinline__ void Product(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, __half>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#endif
}

template <typename T, int kTopK>
__global__ void __launch_bounds__(kThreads) DraftScoresKernel(Args<T> a) {
  constexpr int kHalf = kWarps / 2;
  constexpr int kRowTiles = kTopK / 16;
  constexpr int kColumnTiles = kTopK / 8;
  __shared__ uint32_t static_lists[kTopK == 16 ? 2 * kMaxSlices * kTopK : 1];
  extern __shared__ uint32_t dynamic_lists[];
  uint32_t* const lists = kTopK == 16 ? static_lists : dynamic_lists;
  __shared__ uint32_t merged[kThreads];
  __shared__ int64_t ids[2][kTopK];
  __shared__ float unary[kTopK];
  __shared__ float partial[kWarps][kTopK * kTopK];
  GridLaunchDependents();
  const int row = blockIdx.x;
  const int draft = row % a.drafts;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const float unary_scale = a.unary_scale[draft];
  const float pair_scale = a.pair_scale[draft];
  const int64_t anchor = a.input_ids[static_cast<int64_t>(row / a.drafts) * a.block_length];
  const int steps = a.rank / kRankTile;
  const int entries = a.slices * kTopK;
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) GridWait();
#pragma unroll 1
    for (int i = tid; i < 2 * entries; i += kThreads) {
      const int which = i < entries ? 0 : 1;
      const int entry = i - which * entries;
      lists[i] = draft >= which ? a.partial[static_cast<int64_t>(row - which) * entries + entry] : 0u;
    }
    __syncthreads();
    // The first half of the warps merges the slices of this draft, the other half those of the draft before it. A key
    // of the merge has the position in the lists instead of the one in the slice.
    const int which = warp < kHalf ? 0 : 1;
    uint32_t best = 0;
#pragma unroll 1
    for (int slice = warp % kHalf; slice < a.slices; slice += kHalf) {
      const int entry = slice * kTopK + lane;
      const uint32_t value = lane < kTopK ? lists[which * entries + entry] : 0u;
      best = MergeWarps(best, value != 0 ? ((value >> 12) << 16) | static_cast<uint32_t>(0xffff - entry) : 0u);
    }
    best = MergeBlock(best, merged, kHalf);
    if (warp % kHalf == 0 && lane < kTopK) {
      const int entry = min(static_cast<int>(0xffffu - (best & 0xffffu)), entries - 1);
      const int in_slice = kSlice - 1 - static_cast<int>(lists[which * entries + entry] & (kSlice - 1));
      const int64_t index = min(static_cast<int64_t>(entry / kTopK) * kSlice + in_slice, a.vocab - 1);
      int64_t id = which == 1 && draft == 0 ? anchor : a.token_ids != nullptr ? a.token_ids[index]
                                                                              : index;
      if (which == 0) {
        if (pass == 1) a.candidate_ids[static_cast<int64_t>(row) * kTopK + lane] = static_cast<int32_t>(id);
        unary[lane] = __fmul_rn(ValueOf<T>(best >> 16), unary_scale);
      }
      if (id < 0) id += a.ids;
      ids[which][lane] = id >= 0 && id < a.ids ? id : 0;
    }
    __syncthreads();

    // scores[i][j] = sum over r of (predecessor of i)[r] * hidden[r] * (successor j)[r]
    float d[kRowTiles][kColumnTiles][4] = {};
#pragma unroll 1
    for (int step = warp; step < steps; step += kWarps) {
      const int from = step * kRankTile + 2 * t;
      uint32_t lhs[kRowTiles][4], rhs[kColumnTiles][2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int at = from + half * 8;
        const Pair<T> factor = Unpack<T>(LoadPair(a.hidden + static_cast<int64_t>(row) * a.rank + at));
#pragma unroll
        for (int i = 0; i < 2 * kRowTiles; ++i) {  // the rows g + 8 * i
          const Pair<T> v = Unpack<T>(LoadPair(a.predecessors + ids[1][8 * i + g] * a.rank + at));
          lhs[i / 2][i % 2 + 2 * half] =
              Pack<T>(static_cast<T>(static_cast<float>(v.v[0]) * static_cast<float>(factor.v[0])),
                      static_cast<T>(static_cast<float>(v.v[1]) * static_cast<float>(factor.v[1])));
        }
#pragma unroll
        for (int j = 0; j < kColumnTiles; ++j) {
          rhs[j][half] = LoadPair(a.successors + ids[0][8 * j + g] * a.rank + at);
        }
      }
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
        for (int j = 0; j < kColumnTiles; ++j) Product<T>(d[i][j], lhs[i], rhs[j][0], rhs[j][1]);
      }
    }
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kColumnTiles; ++j) {
        float* cell = &partial[warp][(16 * i + g) * kTopK + 8 * j + 2 * t];
        cell[0] = d[i][j][0];
        cell[1] = d[i][j][1];
        cell[8 * kTopK] = d[i][j][2];
        cell[8 * kTopK + 1] = d[i][j][3];
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int cell = tid; cell < kTopK * kTopK; cell += kThreads) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += partial[w][cell];
      // Rounded one by one, as separate operators do.
      const float score =
          __fadd_rn(__fmul_rn(static_cast<float>(static_cast<T>(sum)), pair_scale), unary[cell % kTopK]);
      if (pass == 1) a.scores[static_cast<int64_t>(row) * kTopK * kTopK + cell] = score;
    }
    __syncthreads();
  }
}

template <auto kKernel, typename T>
cudaError_t LaunchBlocks(cudaStream_t stream, dim3 grid, const Args<T>& args) {
  onnxruntime::cuda::PreferSharedMemory<kKernel>();
  return onnxruntime::cuda::LaunchOverlapped<kKernel>(grid, dim3(kThreads), stream, args);
}

}  // namespace

bool IsSupported() {
  static onnxruntime::cuda::CudaPerDeviceFlag supported;
  return supported.Get(
      [](int) { return onnxruntime::cuda::KernelImagesAtLeast(80, DraftScoresKernel<__nv_bfloat16, 16>); });
}

template <typename T>
Status Launch(cudaStream_t stream, const Args<T>& args) {
  const int rows = args.batch * args.drafts;
  constexpr auto kSelect = DraftTopKKernel<T>;
  CUDA_RETURN_IF_ERROR(LaunchBlocks<kSelect>(stream, dim3(args.slices, rows), args));
  onnxruntime::cuda::StreamLaunchOrder::NoteBarrier(stream);
  constexpr auto kScores16 = DraftScoresKernel<T, 16>;
  constexpr auto kScores32 = DraftScoresKernel<T, 32>;
  if (args.top_k == 16) {
    return CUDA_CALL(LaunchBlocks<kScores16>(stream, dim3(rows), args));
  }
  constexpr int kMaxListBytes = 2 * kMaxSlices * 32 * sizeof(uint32_t);
  const size_t list_bytes = 2 * args.slices * 32 * sizeof(uint32_t);
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(kScores32, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kMaxListBytes));
  onnxruntime::cuda::PreferSharedMemory<kScores32>();
  static onnxruntime::cuda::CudaPerDeviceFlag image;
  return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(image, kScores32, dim3(rows), dim3(kThreads), list_bytes,
                                                      stream, args));
}

template Status Launch<half>(cudaStream_t, const Args<half>&);
template Status Launch<__nv_bfloat16>(cudaStream_t, const Args<__nv_bfloat16>&);

}  // namespace draft_scores
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
