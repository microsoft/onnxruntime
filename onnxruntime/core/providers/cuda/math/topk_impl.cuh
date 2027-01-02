// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "topk_impl.h"
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/shared_inc/cuda_utils.h"
#include "device_atomic_functions.h"
#include "topk_smallk.cuh"
#ifdef ORT_TOPK_ENABLE_HYBRID
#include "topk_hybrid.cuh"
#endif
#include <limits>
#include <type_traits>
// TODO:fix the warnings
#ifdef _MSC_VER
#pragma warning(disable : 4244)
#endif
namespace onnxruntime {
namespace cuda {

using namespace cub;

// CUB's radix sort requires types it natively recognizes (float, double, __half, __nv_bfloat16).
// ORT's BFloat16 wrapper is bitwise compatible with __nv_bfloat16, so map it for CUB sort operations.
template <typename T>
struct CubSortType {
  using type = T;
};

template <>
struct CubSortType<BFloat16> {
  using type = __nv_bfloat16;
};

template <typename T>
struct KV {
  T key;
  int64_t val;
};

#define BT GridDim::maxThreadsPerBlock
#define ALIGN(N) static_cast<int64_t>(pow(2, ceil(log2(static_cast<double>(N)))))
#define FROM(idx) (left_dim + (idx) * mid_dim + right_dim)
#define TO(idx) (to_left_dim + (idx) * mid_dim + right_dim)
#define TRIVIAL (1 == largest ? type_min : type_max)
#define IS_SMALLER(n, m) (n.key < m.key || !(n.key > m.key) && (1 == largest ? n.val > m.val : n.val < m.val))
#define LESS(n, m) ((n) <= (m) ? (n) : (m))

template <typename T>
__global__ void BitonicTopK(const T* X, T* V, int64_t* I, const TArray<int64_t> elem_nums, size_t size, int32_t axis, int64_t K, int64_t aligned_K, int64_t largest, int64_t sorted, int64_t dimension, int64_t aligned_dimension, T type_min, T type_max) {
  int64_t tid = threadIdx.x;
  int64_t bid = blockIdx.x;
  int64_t bdim = blockDim.x;
  extern __shared__ char shared_mem[];
  // Keys and indices sit in two arrays. As pairs, their 16-byte stride put up to eight lanes in one bank.
  auto S_val = reinterpret_cast<int64_t*>(shared_mem);
  auto S_key = reinterpret_cast<T*>(S_val + aligned_dimension);
  auto load = [&](int64_t i) { return KV<T>{S_key[i], S_val[i]}; };
  auto store = [&](int64_t i, const KV<T>& kv) { S_key[i] = kv.key; S_val[i] = kv.val; };
  auto mid_dim = axis == size - 1 ? 1 : elem_nums[axis + 1];
  auto left_dim = bid / mid_dim * elem_nums[axis];
  auto to_left_dim = left_dim * K / dimension;
  auto right_dim = axis == size - 1 ? 0 : bid % elem_nums[axis + 1];
  for (auto i = tid; i < aligned_dimension; i += bdim) {
    S_key[i] = i < dimension ? X[FROM(i)] : TRIVIAL;
    S_val[i] = i;
  }
  __syncthreads();
  // sort each K
  for (int64_t len = 1; len < aligned_K; len <<= 1) {
    auto dir = len << 1;
    for (auto inc = len; inc > 0; inc >>= 1) {
      auto low = tid & (inc - 1);
      auto i = (tid << 1) - low;
      auto j = i + inc;
      if (j < aligned_dimension) {
        auto reverse = (dir & i) == 0;
        auto a = load(i);
        auto b = load(j);
        auto swap = reverse ^ IS_SMALLER(a, b);
        if (swap) {
          store(i, b);
          store(j, a);
        }
      }
      __syncthreads();
    }
    __syncthreads();
  }
  // merge and rebuild K
  for (int64_t len = aligned_K; len < aligned_dimension; len <<= 1) {
    auto dir = len << 1;
    auto i = (tid << 1) - (tid & (len - 1));
    auto j = i + len;
    if (i % dir < aligned_K && j < aligned_dimension) {
      // Entry i wins a tie, since every index in its half is smaller than those in the half of entry j.
      T a = S_key[i];
      T b = S_key[j];
      if (1 == largest ? b > a : b < a) {
        S_key[i] = b;
        S_val[i] = S_val[j];
      }
    }
    __syncthreads();
    for (auto inc = aligned_K >> 1; inc > 0; inc >>= 1) {
      auto ii = (tid << 1) - (tid & (inc - 1));
      auto jj = ii + inc;
      if (ii % dir < aligned_K && jj < aligned_dimension) {
        auto reverse = (dir & ii) == 0;
        auto a = load(ii);
        auto b = load(jj);
        auto swap = reverse ^ IS_SMALLER(a, b);
        if (swap) {
          store(ii, b);
          store(jj, a);
        }
      }
      __syncthreads();
    }
    __syncthreads();
  }
  // save top K
  if (1 == sorted) {
    if (1 == largest) {
      auto start = aligned_K - K;
      if (tid >= start && tid < aligned_K) {
        auto to = TO(aligned_K - 1 - tid);
        V[to] = S_key[tid];
        I[to] = S_val[tid];
      }
    } else {
      if (tid < K) {
        auto to = TO(tid);
        V[to] = S_key[tid];
        I[to] = S_val[tid];
      }
    }
  } else {
    if (1 == largest) {
      auto start = aligned_K - K;
      if (tid < start) {
        S_val[tid] = aligned_dimension;
      }
    } else {
      if (tid >= K && tid < aligned_K) {
        S_val[tid] = aligned_dimension;
      }
    }
    __syncthreads();
    // sort by index ascending
    for (int64_t len = 1; len < aligned_K; len <<= 1) {
      auto dir = len << 1;
      for (int64_t inc = len; inc > 0; inc >>= 1) {
        auto low = tid & (inc - 1);
        auto i = (tid << 1) - low;
        auto j = i + inc;
        if (j < aligned_K) {
          auto reverse = (dir & i) == 0;
          auto a = load(i);
          auto b = load(j);
          auto swap = reverse ^ (a.val < b.val);
          if (swap) {
            store(i, b);
            store(j, a);
          }
        }
        __syncthreads();
      }
      __syncthreads();
    }
    if (tid < K) {
      auto to = TO(tid);
      V[to] = S_key[tid];
      I[to] = S_val[tid];
    }
  }
}

template <typename T>
using RadixKeyType = std::conditional_t<std::is_integral_v<T>, T,
                                        std::conditional_t<sizeof(T) == 8, int64_t,
                                                           std::conditional_t<sizeof(T) == 4, int32_t, int16_t>>>;

// RadixTopK ranks the values by integer keys that have the same sign and order. Zeros of both signs share a key. NaN,
// whatever its sign, ranks above every other value, as in the CPU kernel.
template <typename T>
__device__ __forceinline__ RadixKeyType<T> RadixKey(const T& value) {
  if constexpr (std::is_integral_v<T>) {
    return value;
  } else {
    using Key = RadixKeyType<T>;
    constexpr Key max_key = std::numeric_limits<Key>::max();
    if (_IsNan<T>()(value)) {
      return max_key;
    }
    Key bits;
    memcpy(&bits, &value, sizeof(Key));
    const Key magnitude = bits & max_key;
    return bits < 0 ? -magnitude : magnitude;
  }
}

template <typename T>
__device__ __forceinline__ bool SamePrefix(const T* t0, const T* t1, int64_t skip) {
  return ((*t0) ^ (*t1)) >> skip == 0;
}

template <typename T>
__device__ __forceinline__ int32_t Radix(const T* t, int64_t skip) {
  return ((*t) >> skip) & 255;
}

template <typename T>
__device__ void SetByte(T* t, int64_t byte) {
  (*t) |= byte;
}

template <typename T, int64_t THREADS, int64_t KPT>
__global__ void RadixTopK(const T* X, T* V, int64_t* I, const TArray<int64_t> elem_nums, size_t size, int32_t axis, int64_t K, int64_t largest, int64_t sorted, int64_t dimension) {
  auto tid = threadIdx.x;
  auto bid = blockIdx.x;
  extern __shared__ char shared_mem[];
  auto H = (uint32_t*)shared_mem;
  auto mid_dim = axis == size - 1 ? 1 : elem_nums[axis + 1];
  auto left_dim = bid / mid_dim * elem_nums[axis];
  auto to_left_dim = left_dim * K / dimension;
  auto right_dim = axis == size - 1 ? 0 : bid % elem_nums[axis + 1];
  using Key = RadixKeyType<T>;
  Key Kth = 0, flip = 0;
  typedef BlockReduce<uint32_t, THREADS> BlockReduce;
  typedef cub::BlockRadixSort<Key, THREADS, KPT, int64_t> CubBlockRadixSort;
  __shared__ union {
    typename BlockReduce::TempStorage reduce;
    typename CubBlockRadixSort::TempStorage sort;
  } temp_storage;
  // Calls f with the key of each element that this thread counts.
  const auto for_each_key = [&](auto f) {
    if (1 == mid_dim) {
      for (int64_t x_i = tid; x_i < dimension; x_i += THREADS) {
        f(RadixKey(X[FROM(x_i)]));
      }
    } else {
      // Not unrolled: with more loads in flight, the blocks of neighboring columns lose the cache lines that they share.
#pragma unroll 1
      for (int64_t x_i = tid; x_i < dimension; x_i += THREADS) {
        f(RadixKey(X[FROM(x_i)]));
      }
    }
  };
  uint32_t positive = 0, negative = 0;
  for_each_key([&](Key x) {
    if (x > 0) {
      ++positive;
    } else if (x < 0) {
      ++negative;
    }
  });
  __syncthreads();
  positive = BlockReduce(temp_storage.reduce).Sum(positive);
  __syncthreads();
  negative = BlockReduce(temp_storage.reduce).Sum(negative);
  if (0 == tid) {
    H[0] = positive;
    H[1] = negative;
  }
  __syncthreads();
  positive = H[0];
  negative = H[1];
  __syncthreads();
  // The number of elements equal to Kth that are selected, here for Kth == 0.
  uint32_t equal_quota = K - (1 == largest ? positive : negative);
  if ((1 == largest && (K <= positive || dimension - K + 1 <= negative)) ||
      (0 == largest && (K <= negative || dimension - K + 1 <= positive))) {
    const bool from_end = K > (1 == largest ? positive : negative);  // the rank KK of Kth is counted from the end
    uint32_t KK = K;
    if (1 == largest) {
      if (KK > positive) {
        KK = dimension - KK + 1;
        flip = (Key)-1;
      }
    } else {
      if (KK > negative) {
        KK = dimension - KK + 1;
      } else {
        flip = (Key)-1;
      }
    }
#pragma unroll
    for (int64_t byte = sizeof(T) - 1; byte > -1; --byte) {
      if (tid < 256) H[tid] = 0;
      __syncthreads();
      auto skip = 8 * byte, prev_skip = 8 * (byte + 1);
      for_each_key([&](Key key) {
        // Negative keys are searched as ~key, which unlike -key does not overflow for the lowest integer.
        Key x = flip ^ key;
        if (x > flip && (byte == sizeof(T) - 1 || SamePrefix(&x, &Kth, prev_skip))) {
          atomicAdd(&H[Radix(&x, skip)], 1);
        }
      });
      __syncthreads();
      int64_t radix = 255;
      for (; radix > 0 && H[radix] < KK; --radix) {
        KK -= H[radix];
      }
      SetByte(&Kth, radix << skip);
      // After the last byte, H[radix] elements are equal to Kth, and KK is the rank of Kth among them.
      equal_quota = from_end ? H[radix] - KK + 1 : KK;
      __syncthreads();
    }
    Kth ^= flip;
  }
  // The elements are selected in steps of one element per thread, which yields the outputs in index order. The value for
  // the next step is loaded while the block synchronizes the counts of this step.
  const uint32_t warp = tid / GPU_WARP_SIZE, lane = tid % GPU_WARP_SIZE, lower_lanes = (1U << lane) - 1;
  uint32_t output_i = 0;
  T next = X[FROM(tid)];  // in range because BitonicTopK handles dimensions up to THREADS
  for (int64_t step_begin = 0; step_begin < dimension; step_begin += THREADS) {
    const int64_t x_i = step_begin + tid;
    const T value = next;
    if (x_i + THREADS < dimension) {
      next = X[FROM(x_i + THREADS)];
    }
    const Key x = RadixKey(value);
    const bool is_superior = x_i < dimension && ((1 == largest && x > Kth) || (0 == largest && x < Kth));
    const bool is_equal = x_i < dimension && x == Kth;
    // The low half of each count is for the superior elements, the high half for the equal ones.
    const uint32_t superiors = __ballot_sync(~0U, is_superior), equals = __ballot_sync(~0U, is_equal);
    if (0 == lane) {
      H[warp] = __popc(superiors) | __popc(equals) << 16;
    }
    if (0 == __syncthreads_or(superiors | equals)) {
      continue;
    }
    uint32_t before = __popc(superiors & lower_lanes) | __popc(equals & lower_lanes) << 16, total = 0;
    for (uint32_t i = 0; i < THREADS / GPU_WARP_SIZE; ++i) {
      before += i < warp ? H[i] : 0;
      total += H[i];
    }
    __syncthreads();
    const uint32_t equal_rank = before >> 16;
    if (is_superior || (is_equal && equal_rank < equal_quota)) {
      auto to_i = TO(output_i + (before & 0xffff) + LESS(equal_rank, equal_quota));
      V[to_i] = value;
      I[to_i] = x_i;
    }
    const uint32_t equal_selected = LESS(total >> 16, equal_quota);
    output_i += (total & 0xffff) + equal_selected;
    equal_quota -= equal_selected;
  }
  __syncthreads();
  if (1 == sorted) {
    const Key reverse = 1 == largest ? 0 : -1;  // ~key reverses the order
    Key keys[KPT];
    int64_t vals[KPT];
    for (int64_t k_i = tid * KPT, k_c = 0; k_c < KPT; ++k_i, ++k_c) {
      if (k_i < K) {
        auto to_i = TO(k_i);
        keys[k_c] = reverse ^ RadixKey(V[to_i]);
        vals[k_c] = I[to_i];
      } else {
        // The padding stays last: the sort is stable, and no selected element ranks below Kth.
        keys[k_c] = reverse ^ Kth;
      }
    }
    __syncthreads();
    CubBlockRadixSort(temp_storage.sort).SortDescendingBlockedToStriped(keys, vals);
    __syncthreads();
#pragma unroll
    for (int64_t k_c = 0; k_c < KPT; ++k_c) {
      auto k_i = tid + k_c * THREADS;
      if (k_i < K) {
        auto to_i = TO(k_i);
        V[to_i] = X[FROM(vals[k_c])];  // the key does not keep the bits of a NaN or the sign of a zero
        I[to_i] = vals[k_c];
      }
    }
  }
}

template <typename T>
__global__ void FillInput(const T* input_x, T* output_v, int64_t* output_i, const TArray<int64_t> elem_nums, size_t size, int32_t axis, int64_t K, int64_t offset, int64_t dimension) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(id, dimension);
  auto left = offset / (axis == size - 1 ? 1 : elem_nums[axis + 1]) * elem_nums[axis];
  auto right = axis == size - 1 ? 0 : offset % elem_nums[axis + 1];
  auto input_offset = left + id * (axis == size - 1 ? 1 : elem_nums[axis + 1]) + right;
  output_v[id] = input_x[input_offset];
  output_i[id] = id;
}

template <typename T>
__global__ void FillOutput(const T* input_v, const int64_t* input_i, T* output_v, int64_t* output_i, const TArray<int64_t> elem_nums, size_t size, int32_t axis, int64_t K, int64_t offset, int64_t dimension) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(id, K);
  auto left = offset / (axis == size - 1 ? 1 : elem_nums[axis + 1]) * elem_nums[axis] * K / dimension;
  auto right = axis == size - 1 ? 0 : offset % elem_nums[axis + 1];
  auto output_offset = left + id * (axis == size - 1 ? 1 : elem_nums[axis + 1]) + right;
  output_v[output_offset] = input_v[id];
  output_i[output_offset] = input_i[id];
}

// template is used to avoid linking issue, since __global__ function cannot be inline-ed
template <typename T>
__global__ void ExcludeOutput(T* output_i, T K, T dimension) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(id, dimension);
  if (id >= K) {
    output_i[id] = dimension;
  }
}

template <typename T>
Status TopKImpl(const CudaKernel* kernel, bool use_deterministic_compute,
                cudaStream_t stream, void* alloc_stream, const T* input_x, T* output_v, int64_t* output_i,
                const TArray<int64_t>& elem_nums, size_t size, int32_t axis, int64_t K, int64_t largest,
                int64_t sorted, int64_t N, int64_t dimension) {
  typedef typename ToCudaType<T>::MappedType CudaT;
  using CubT = typename CubSortType<CudaT>::type;
  const CudaT* input_x_ptr = reinterpret_cast<const CudaT*>(input_x);
  CudaT* output_v_ptr = reinterpret_cast<CudaT*>(output_v);

#ifdef ORT_TOPK_ENABLE_HYBRID
  if constexpr (std::is_same_v<CudaT, float> || std::is_same_v<CudaT, __half> ||
                std::is_same_v<CudaT, BFloat16> || std::is_same_v<CudaT, __nv_bfloat16>) {
    if (axis == static_cast<int32_t>(size) - 1 && largest == 1 && sorted == 1 &&
        hybrid_topk::IsPreferred(N, dimension, K) &&
        hybrid_topk::IsSupported(kernel, N, dimension, K)) {
      return hybrid_topk::Run(kernel, stream, alloc_stream, input_x_ptr, output_v_ptr, output_i,
                              static_cast<int>(N), static_cast<int>(dimension), static_cast<int>(K));
    }
  }
#endif

  if constexpr (smallk_topk::Supported<CudaT>::value) {
    if (smallk_topk::IsSupported(kernel, axis, size, N, dimension, K)) {
      // ONNX leaves output order unspecified when sorted == 0. SmallK keeps value order in both modes.
      return smallk_topk::Run(kernel, stream, alloc_stream, input_x_ptr, output_v_ptr, output_i,
                              N, dimension, K, largest);
    }
  }

  auto aligned_K = ALIGN(K);
  auto aligned_dimension = ALIGN(dimension);
  if (aligned_dimension <= GridDim::maxThreadsPerBlock) {
    BitonicTopK<CudaT><<<N, GridDim::maxThreadsPerBlock, aligned_dimension * (sizeof(int64_t) + sizeof(CudaT)), stream>>>(
        input_x_ptr, output_v_ptr, output_i, elem_nums, size, axis, K, aligned_K, largest, sorted, dimension,
        aligned_dimension, NumericLimits<CudaT>::Lowest(), NumericLimits<CudaT>::Max());
  } else if (K <= BT * 16 || 0 == sorted) {
    if (use_deterministic_compute) {
      static std::once_flag log_warning;
      std::call_once(log_warning, []() {
        LOGS_DEFAULT(WARNING) << "Non-deterministic TopKImpl kernel is called, its outputs may still be nondeterministic.";
      });
    }

    if (BT * 2 >= K || 0 == sorted) {
      RadixTopK<CudaT, BT, 2><<<N, BT, 256 * sizeof(uint32_t), stream>>>(
          input_x_ptr, output_v_ptr, output_i, elem_nums, size, axis, K, largest, sorted, dimension);
    } else if (BT * 4 >= K) {
      RadixTopK<CudaT, BT, 4><<<N, BT, 256 * sizeof(uint32_t), stream>>>(
          input_x_ptr, output_v_ptr, output_i, elem_nums, size, axis, K, largest, sorted, dimension);
    } else if (BT * 8 >= K) {
      RadixTopK<CudaT, BT, 8><<<N, BT, 256 * sizeof(uint32_t), stream>>>(
          input_x_ptr, output_v_ptr, output_i, elem_nums, size, axis, K, largest, sorted, dimension);
    } else {
      RadixTopK<CudaT, BT, 16><<<N, BT, 256 * sizeof(uint32_t), stream>>>(
          input_x_ptr, output_v_ptr, output_i, elem_nums, size, axis, K, largest, sorted, dimension);
    }
  } else {
    auto input_key_buffer = kernel->GetScratchBuffer<CudaT>(dimension, alloc_stream);
    auto output_key_buffer = kernel->GetScratchBuffer<CudaT>(dimension, alloc_stream);
    auto input_value_buffer = kernel->GetScratchBuffer<int64_t>(dimension, alloc_stream);
    auto output_value_buffer = kernel->GetScratchBuffer<int64_t>(dimension, alloc_stream);
    auto* input_key = input_key_buffer.get();
    auto* output_key = output_key_buffer.get();
    auto* input_value = input_value_buffer.get();
    auto* output_value = output_value_buffer.get();
    // CUB sort requires native CUDA types; cast through CubSortType for BFloat16 → __nv_bfloat16 mapping.
    auto* input_key_cub = reinterpret_cast<CubT*>(input_key);
    auto* output_key_cub = reinterpret_cast<CubT*>(output_key);
    size_t temp_bytes = 0;
    CUDA_RETURN_IF_ERROR(cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, input_key_cub, output_key_cub, input_value, output_value, dimension, 0, sizeof(CubT) * 8, stream));
    auto temp_storage_buffer = kernel->GetScratchBuffer<char>(temp_bytes, alloc_stream);
    auto* temp_storage = temp_storage_buffer.get();
    auto blocks_per_grid_D = static_cast<int>(CeilDiv(dimension, BT));
    auto blocks_per_grid_K = static_cast<int>(CeilDiv(K, BT));
    for (int64_t i = 0; i < N; i++) {
      FillInput<CudaT><<<blocks_per_grid_D, BT, 0, stream>>>(input_x_ptr, input_key, input_value, elem_nums, size, axis, K, i, dimension);
      CUDA_RETURN_IF_ERROR(1 == largest ? cub::DeviceRadixSort::SortPairsDescending(temp_storage, temp_bytes, input_key_cub, output_key_cub, input_value, output_value, dimension, 0, sizeof(CubT) * 8, stream)
                                        : cub::DeviceRadixSort::SortPairs(temp_storage, temp_bytes, input_key_cub, output_key_cub, input_value, output_value, dimension, 0, sizeof(CubT) * 8, stream));
      if (1 == sorted) {
        FillOutput<CudaT><<<blocks_per_grid_K, BT, 0, stream>>>(output_key, output_value, output_v_ptr, output_i, elem_nums, size, axis, K, i, dimension);
      } else {  // reorder by ascending index
        ExcludeOutput<int64_t><<<blocks_per_grid_D, BT, 0, stream>>>(output_value, K, dimension);
        CUDA_RETURN_IF_ERROR(cub::DeviceRadixSort::SortPairs(temp_storage, temp_bytes, output_value, input_value, output_key_cub, input_key_cub, dimension, 0, sizeof(CubT) * 8, stream));
        FillOutput<CudaT><<<blocks_per_grid_K, BT, 0, stream>>>(input_key, input_value, output_v_ptr, output_i, elem_nums, size, axis, K, i, dimension);
      }
    }
  }
  return Status::OK();
}

#define TOPKIMPLE(T) template Status TopKImpl<T>(const CudaKernel* kernel,         \
                                                 bool use_deterministic_compute,   \
                                                 cudaStream_t stream,              \
                                                 void* alloc_stream,               \
                                                 const T* input_x,                 \
                                                 T* output_v,                      \
                                                 int64_t* output_i,                \
                                                 const TArray<int64_t>& elem_nums, \
                                                 size_t size,                      \
                                                 int32_t axis,                     \
                                                 int64_t K,                        \
                                                 int64_t largest,                  \
                                                 int64_t sorted,                   \
                                                 int64_t N,                        \
                                                 int64_t dimension)

// This file is causing excessive long compilation time. Split all those compilations into multiple
// translation units to speed it up.
TOPKIMPLE(TOPK_IMPL_TYPE);

}  // namespace cuda
}  // namespace onnxruntime
