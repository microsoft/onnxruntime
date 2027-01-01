// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv_fp4.h"

#include <cuda_fp16.h>
#include <type_traits>

// Shared INT/FP4 profiled-shape thresholds.
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv.h"
// Shared device-side kernels + launch/dispatch helpers (fpA_intB_gemv namespace).
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv_device.cuh"
#include "contrib_ops/cuda/llm/common/cuda_runtime_utils.h"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "core/platform/env_var_utils.h"

namespace onnxruntime::llm {
namespace kernels {
namespace moe_gemv {

namespace fiv = onnxruntime::llm::kernels::fpA_intB_gemv;

// Tiling knobs swept by the FP4 GEMV autotuner. These mirror the INT path's default m-tile
// config (kDefaultCtaN/kDefaultThreads) plus two alternative tilings (kCtaN16/kThreads64).
static constexpr int kDefaultCtaN = 8;
static constexpr int kDefaultThreads = 128;
static constexpr int kCtaN16 = 16;
static constexpr int kThreads64 = 64;

int CtaNForConfig(MoeGemvConfig config) {
  return config == MoeGemvConfig::kCtaN16 ? kCtaN16 : kDefaultCtaN;
}

// Opt-in interleaved MXFP4 GEMV path (env ORT_FP4_GEMV_INTERLEAVED=1). See moe_gemv_fp4.h.
// Parsed once via ORT's environment helper for consistent parsing/thread-safety. Off by
// default so the shipped single-pass ColumnMajor path stays byte-for-byte unchanged.
bool Fp4MoeGemvUseInterleaved() {
  const static bool enabled =
      onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_FP4_GEMV_INTERLEAVED", 0) == 1;
  return enabled;
}

// Override for the interleaved path (env ORT_FP4_GEMV_INTERLEAVED_HALFACC=1). When set, the
// interleaved GEMV forces 16-bit (AccT=TypeA) accumulation for BOTH fp16 and bf16, overriding the
// default dtype-conditional Fp4GemvAccT policy (fp16->fp16 accum, bf16->fp32 accum). Forcing
// 16-bit on bf16 regresses bf16 accuracy, so this override is off by default.
bool Fp4MoeGemvInterleavedHalfAccum() {
  const static bool enabled =
      onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_FP4_GEMV_INTERLEAVED_HALFACC", 0) == 1;
  return enabled;
}

// Interleaved-path tiling: a smaller CtaN than the default (8) to recover the occupancy the
// interleaved layout + fp32 accumulation cost. CtaN must be even (kernel static_assert) and a
// divisor that keeps n % (CtaN*kInterleave) == 0 for the target shapes. kInterleave = 4 here.
static constexpr int kInterleavedCtaN = 4;
static constexpr int kInterleavedThreads = 128;

// Opt-out for the shape-derived default tiling (env ORT_FP4_GEMV_DEFAULT_TILING=0), which
// restores the fixed kDefaultCtaN/kDefaultThreads tiling for every shape.
static bool Fp4MoeGemvUseDefaultTilingHeuristic() {
  static bool const enabled =
      onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_FP4_GEMV_DEFAULT_TILING", 1) == 1;
  return enabled;
}

// Blocks per SM required before a 64-thread block is worth it. The grid is fixed by
// (expanded_num_rows, n / CtaN) and does not depend on Threads, so halving the block size halves
// the threads each block contributes to residency. These kernels are register-limited (about 72
// registers/thread on sm_90, so roughly 900 resident threads/SM), which a 128-thread block reaches
// with ~7 resident blocks and a 64-thread block only with ~14. Requiring 16 blocks/SM therefore
// keeps the SM just as full while halving the epilogue's reduction width.
static constexpr int64_t kMinBlocksPerSmForThreads64 = 16;

MoeGemvConfig Fp4MoeGemvDefaultConfig(int64_t expanded_num_rows, int64_t n, int64_t k,
                                      int multi_processor_count) {
  // The interleaved path pins its own CtaN/Threads and ignores `config`.
  if (Fp4MoeGemvUseInterleaved() || !Fp4MoeGemvUseDefaultTilingHeuristic()) {
    return MoeGemvConfig::kDefault;
  }
  // Each block walks K in strides of CtaK = StepK * Threads, with StepK = 128 / activation_bits.
  constexpr int64_t kStepK = 128 / 16;
  constexpr int64_t kDefaultCtaK = kStepK * kDefaultThreads;

  // (a) Idle threads. When CtaK > k the tail of every block never enters the K loop at all, so a
  //     128-thread block leaves half its threads doing nothing (NVFP4 fc2 has k = inter_size,
  //     e.g. 512 against CtaK = 1024). Narrowing the block is a pure win here.
  if (kDefaultCtaK > k) {
    return MoeGemvConfig::kThreads64;
  }

  // (b) Epilogue cost. The MAC work per block is fixed by (CtaN, k) regardless of Threads, but the
  //     epilogue reduces partial sums across Threads/32 warps through shared memory. A narrower
  //     block does the same math with half the barriers and a shallower reduction tree, so prefer
  //     it whenever the grid is large enough that the SM still fills up (see the constant above).
  const int64_t blocks = expanded_num_rows * (n / kDefaultCtaN);
  if (blocks >= kMinBlocksPerSmForThreads64 * multi_processor_count) {
    return MoeGemvConfig::kThreads64;
  }
  return MoeGemvConfig::kDefault;
}

// --- MXFP4 (e2m1) GEMV: non-interleaved ColumnMajor layout (kInterleave = 1) ---
// Weights are the QMoERepackFP4ColToRow output ([experts, n, k/2] row-major, two e2m1
// codes per byte, even-K in the low nibble). Block scales are the
// LaunchQMoECombineFp4ScalesForGemv output ([experts, k/32, n] in TypeA, already folded with
// the per-expert global scale). The kernel decodes e2m1 in-register via Fp4I2FConverter.
template <typename T>
struct Fp4ADetails;
template <>
struct Fp4ADetails<half> {
  using Type = fiv::FP16DetailsA;
};
#ifdef ENABLE_BF16
template <>
struct Fp4ADetails<__nv_bfloat16> {
  using Type = fiv::BF16DetailsA;
};
#endif

// TileSizeK is unused by the ColumnMajor (kInterleave = 1) indexing/reduction beyond the
// shmem-write lane gating (only lane 0 of each warp writes), so 64 matches the INT convention.
static constexpr int kTileSizeKFp4 = 64;
template <typename T>
using Fp4KernelDetails =
    fiv::KernelDetails<typename Fp4ADetails<T>::Type, fiv::Fp4DetailsW, fiv::ColumnMajor, false, kTileSizeKFp4>;

// Interleaved Details. ColumnMajorInterleaved with TileSizeK = 64 and kElemBits = 4
// gives kInterleave = 128*8/(64*4) = 4, kStepK = 128/4 = 32, kThreadsPerInterleavedTile =
// 64/32 = 2. The linear Fp4I2FConverter is reused (UseInterleavedConverter = false): the
// preprocessor's layout-only steps 1-3 produce exactly the nibble order the linear converter
// expects. Weights for this layout are produced by the interleaved branch of
// QMoE::PrePackRepackFP4Weights (CUTLASS fpA_intB W4_A16 preprocessor, apply_bias_interleave=false).
template <typename T>
using Fp4KernelDetailsInterleaved =
    fiv::KernelDetails<typename Fp4ADetails<T>::Type, fiv::Fp4DetailsW, fiv::ColumnMajorInterleaved, false,
                       kTileSizeKFp4>;

// Same interleaved Details, but with UseInterleavedConverter = true so the e2m1 decoder inverts
// the `[e0,e2,e4,e6,e1,e3,e5,e7]` nibble pair-interleave on the fly. That is preprocessor step 4
// (interleave_without_bias), i.e. exactly the layout the SM80 grouped GEMM consumes. Selecting
// this variant lets the decode GEMV read the *same* pre-packed buffer the SM80 prefill uses, so
// the MXFP4 expert weights are stored once instead of twice (~9 GiB saved for gpt-oss-20b).
// Each word is un-permuted with a few register ops before the shared packed decode.
template <typename T>
using Fp4KernelDetailsSm80Pair =
    fiv::KernelDetails<typename Fp4ADetails<T>::Type, fiv::Fp4DetailsW, fiv::ColumnMajorInterleaved, true,
                       kTileSizeKFp4>;

// Carries a Details type into a generic lambda so the interleaved and pair-interleaved launch
// bodies can be shared instead of duplicated.
template <typename U>
struct TypeTag {
  using type = U;
};

// Interleaved-path accumulation policy (dtype-conditional). fp16 has a 10-bit mantissa, so 16-bit
// (half) accumulation over the interleaved kStepK=32 chains stays within tolerance and keeps
// register use low. bf16 has only 7 mantissa bits, so 16-bit accumulation loses too much precision
// (bf16 fails tolerance) and must accumulate in fp32. The ORT_FP4_GEMV_INTERLEAVED_HALFACC override
// forces 16-bit accum for BOTH dtypes.
template <typename T>
using Fp4GemvAccT = std::conditional_t<std::is_same<T, half>::value, half, float>;

template <bool NativeDecode = false>
__device__ __forceinline__ float DecodeE4M3Fn(uint8_t code) {
#if defined(ORT_CUDA_TYPE_HELPER_HAS_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (NativeDecode) {
    return onnxruntime::contrib::cuda::e4m3_to_float(code);
  }
#endif
  const int sign = code & 0x80;
  const int exponent = (code >> 3) & 0x0f;
  const int mantissa = code & 0x07;
  if ((code & 0x7f) == 0) {
    return sign ? -0.0f : 0.0f;
  }
  if (exponent == 0x0f && mantissa == 0x07) {
    return __int_as_float(0x7fffffff);
  }
  const float value = exponent == 0
                          ? static_cast<float>(mantissa) * 0.001953125f
                          : __int_as_float(((exponent + 120) << 23) | (mantissa << 20));
  return sign ? -value : value;
}

template <typename T, bool FusedSwiGlu, bool EnableBias>
__device__ __forceinline__ void StoreMoeGemvFp4Pair(
    float acc0, float acc1, const T* expert_bias, T* out, int row, int column, int output_columns,
    int expert, cutlass_kernels::ActivationParams activation_params) {
  if constexpr (EnableBias) {
    acc0 += static_cast<float>(expert_bias[column]);
    acc1 += static_cast<float>(expert_bias[column + 1]);
  }
  if constexpr (FusedSwiGlu) {
    const float* alpha = activation_params.swiglu_alpha;
    const float* beta = activation_params.swiglu_beta;
    const float* limit = activation_params.swiglu_limit;
    const float activation_alpha = alpha ? alpha[expert] : activation_params.alpha;
    const float activation_beta = beta ? beta[expert] : activation_params.beta;
    if (activation_params.is_situ) {
      const float act_g = (activation_alpha * tanhf(acc0 / activation_alpha)) * (1.0f / (1.0f + expf(-acc0)));
      const float act_u = (activation_beta > 0.0f) ? (activation_beta * tanhf(acc1 / activation_beta)) : acc1;
      out[static_cast<int64_t>(row) * (output_columns / 2) + column / 2] = static_cast<T>(act_g * act_u);
      return;
    }
    const float activation_limit = limit ? limit[expert] : activation_params.limit;
    if (isfinite(activation_limit)) {
      acc0 = fminf(acc0, activation_limit);
      acc1 = fminf(fmaxf(acc1, -activation_limit), activation_limit);
    }
    acc1 += activation_beta;
    const float sigmoid = 1.0f / (1.0f + expf(-activation_alpha * acc0));
    out[static_cast<int64_t>(row) * (output_columns / 2) + column / 2] = static_cast<T>(acc0 * sigmoid * acc1);
  } else {
    out[static_cast<int64_t>(row) * output_columns + column] = static_cast<T>(acc0);
    out[static_cast<int64_t>(row) * output_columns + column + 1] = static_cast<T>(acc1);
  }
}

__device__ __forceinline__ float DecodeE8M0(uint8_t code) {
  if (code == 0xff) {
    return __int_as_float(0x7fffffff);
  }
  return ldexpf(1.0f, static_cast<int>(code) - 127);
}

// NVFP4/MXFP4 schema weights are [E, K, N/2], with adjacent output columns in the two nibbles of
// each byte. Transpose an N16/K1024 tile in shared memory so 64 independent K groups can
// reuse each block scale for 16 values (or 32 values for MXFP4). Padding distributes compute-time reads across banks.
template <typename T, bool FusedSwiGlu, bool EnableBias, bool IsMxfp4 = false>
__global__ void MoeGemvFp4RawNPackedKernel(
    const T* act, const uint8_t* weight, const uint8_t* block_scales, const float* global_scales,
    const T* bias, T* out,
    const int64_t* expert_first_token_offset, const int* permuted_row_to_expert, int num_experts,
    int64_t weight_expert_stride, int64_t scale_expert_stride, int n, int k,
    cutlass_kernels::ActivationParams activation_params,
    const int* permuted_row_to_source_row, int num_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = 4;
  constexpr int kColsPerThread = 8;
  constexpr int kNLanes = 2;
  constexpr int kKLanes = kWarpsPerBlock * kWarpSize / kNLanes;
  constexpr unsigned kFullMask = 0xffffffffu;

  const int row = static_cast<int>(blockIdx.x);
  int expert = permuted_row_to_expert != nullptr ? permuted_row_to_expert[row] : 0;
#pragma unroll 1
  for (int e = 0; e < num_experts && permuted_row_to_expert == nullptr; ++e) {
    if (row >= static_cast<int>(expert_first_token_offset[e + 1])) {
      expert = e + 1;
      continue;
    }
    break;
  }
  if (expert < 0 || expert >= num_experts) {
    return;
  }

  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  const int n_lane = lane % kNLanes;
  const int k_lane = threadIdx.x / kNLanes;
  const int n_base = (static_cast<int>(blockIdx.y) * kNLanes + n_lane) * kColsPerThread;
  const int source_row = permuted_row_to_source_row ? permuted_row_to_source_row[row] % num_rows : row;

  const T* row_act = act + static_cast<int64_t>(source_row) * k;
  const uint8_t* expert_weight = weight + static_cast<int64_t>(expert) * weight_expert_stride;
  const uint8_t* expert_scales = block_scales + static_cast<int64_t>(expert) * scale_expert_stride;
  const float global_scale = global_scales[expert];
  const T* expert_bias = EnableBias ? bias + static_cast<int64_t>(expert) * n : nullptr;

  __shared__ uint32_t weight_tile[kKLanes][kNLanes][17];
  float accumulators[kColsPerThread] = {};
  for (int k_tile = 0; k_tile < k; k_tile += kKLanes * 16) {
    for (int tile_row = threadIdx.x; tile_row < kKLanes * 16; tile_row += kWarpSize * kWarpsPerBlock) {
      const int tile_n = static_cast<int>(blockIdx.y) * kNLanes * kColsPerThread;
      uint2 packed = {};
      if (k_tile + tile_row < k) {
        const int reduction_column = k_tile + tile_row;
        const uint8_t* weights = expert_weight + static_cast<int64_t>(reduction_column) * (n / 2);
        if (n % (kNLanes * kColsPerThread) == 0) {
          packed = *reinterpret_cast<const uint2*>(weights + tile_n / 2);
        } else {
#pragma unroll
          for (int vector = 0; vector < kNLanes; ++vector) {
            uint32_t word = 0;
#pragma unroll
            for (int pair = 0; pair < kColsPerThread / 2; ++pair) {
              const int column = tile_n + vector * kColsPerThread + pair * 2;
              if (column < n) {
                word |= static_cast<uint32_t>(weights[column / 2]) << (pair * 8);
              }
            }
            reinterpret_cast<uint32_t*>(&packed)[vector] = word;
          }
        }
      }
      weight_tile[tile_row / 16][0][tile_row % 16] = packed.x;
      weight_tile[tile_row / 16][1][tile_row % 16] = packed.y;
    }
    __syncthreads();
    const int k_base = k_tile + k_lane * 16;
    if (k_base < k) {
      alignas(4) T scales[kColsPerThread];
#pragma unroll
      for (int col = 0; col < kColsPerThread; ++col) {
        if constexpr (IsMxfp4) {
          scales[col] = n_base + col < n
                            ? static_cast<T>(DecodeE8M0(expert_scales[static_cast<int64_t>(n_base + col) *
                                                                          (k / 32) +
                                                                      k_base / 32]) *
                                             global_scale)
                            : static_cast<T>(0.0f);
        } else {
          scales[col] = n_base + col < n
                            ? static_cast<T>(DecodeE4M3Fn(expert_scales[static_cast<int64_t>(n_base + col) *
                                                                            (k / 16) +
                                                                        k_base / 16]) *
                                             global_scale)
                            : static_cast<T>(0.0f);
        }
      }
      alignas(16) T activations[16];
      reinterpret_cast<uint4*>(activations)[0] = reinterpret_cast<const uint4*>(row_act + k_base)[0];
      reinterpret_cast<uint4*>(activations)[1] = reinterpret_cast<const uint4*>(row_act + k_base)[1];
#pragma unroll
      for (int element = 0; element < 16; ++element) {
        uint32_t packed = weight_tile[k_lane][n_lane][element];
        const float activation = static_cast<float>(activations[element]);
        alignas(4) T decoded[kColsPerThread];
        fiv::Fp4I2FConverter<T>::template convert<kColsPerThread>(&packed, decoded);
        using PackedT = std::conditional_t<std::is_same_v<T, half>, half2, __nv_bfloat162>;
#pragma unroll
        for (int pair = 0; pair < kColsPerThread / 2; ++pair) {
          reinterpret_cast<PackedT*>(decoded)[pair] =
              __hmul2(reinterpret_cast<const PackedT*>(decoded)[pair],
                      reinterpret_cast<const PackedT*>(scales)[pair]);
        }
#pragma unroll
        for (int col = 0; col < kColsPerThread; ++col) {
          accumulators[col] += static_cast<float>(decoded[col]) * activation;
        }
      }
    }
    __syncthreads();
  }

  __shared__ float partials[kWarpsPerBlock][kColsPerThread][kNLanes];
#pragma unroll
  for (int col = 0; col < kColsPerThread; ++col) {
    accumulators[col] += __shfl_xor_sync(kFullMask, accumulators[col], 2);
    accumulators[col] += __shfl_xor_sync(kFullMask, accumulators[col], 4);
    accumulators[col] += __shfl_xor_sync(kFullMask, accumulators[col], 8);
    accumulators[col] += __shfl_xor_sync(kFullMask, accumulators[col], 16);
    if (lane < kNLanes) {
      partials[warp][col][n_lane] = accumulators[col];
    }
  }
  __syncthreads();
  if (k_lane != 0 || n_base >= n) {
    return;
  }

#pragma unroll
  for (int col = 0; col < kColsPerThread; col += 2) {
    const int n0 = n_base + col;
    if (n0 >= n) {
      continue;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int partial = 0; partial < kWarpsPerBlock; ++partial) {
      acc0 += partials[partial][col][n_lane];
      acc1 += partials[partial][col + 1][n_lane];
    }
    StoreMoeGemvFp4Pair<T, FusedSwiGlu, EnableBias>(
        acc0, acc1, expert_bias, out, row, n0, n, expert, activation_params);
  }
#endif
}

template <typename T, bool FusedSwiGlu, bool EnableBias, int KLanes = 8, bool ReuseExpertRows = false, bool NativeScale = false, bool IsMxfp4 = false>
__global__ void MoeGemvFp4RawKPackedKernel(
    const T* act, const uint8_t* weight, const uint8_t* block_scales, const float* global_scales,
    const T* bias, T* out,
    const int64_t* expert_first_token_offset, const int* permuted_row_to_expert, int num_experts,
    int64_t weight_expert_stride, int64_t scale_expert_stride, int output_columns, int reduction_size,
    cutlass_kernels::ActivationParams activation_params,
    const int* permuted_row_to_source_row, int num_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kKLanes = KLanes;
  constexpr int kBlockSize = 16;
  constexpr int kColsPerBlock = 128 / kKLanes;
  static_assert(kKLanes == 4 || kKLanes == 8);
  constexpr unsigned kFullMask = 0xffffffffu;
  using PackedT = std::conditional_t<std::is_same_v<T, half>, half2, __nv_bfloat162>;

  const int row = static_cast<int>(blockIdx.x);
  int expert = permuted_row_to_expert != nullptr ? permuted_row_to_expert[row] : 0;
#pragma unroll 1
  for (int expert_index = 0; expert_index < num_experts && permuted_row_to_expert == nullptr; ++expert_index) {
    if (row >= static_cast<int>(expert_first_token_offset[expert_index + 1])) {
      expert = expert_index + 1;
      continue;
    }
    break;
  }
  if (expert < 0 || expert >= num_experts) {
    return;
  }

  const int column = static_cast<int>(blockIdx.y) * kColsPerBlock + threadIdx.x / kKLanes;
  bool second_row = false;
  if constexpr (ReuseExpertRows) {
    const int first = static_cast<int>(expert_first_token_offset[expert]);
    const int end = static_cast<int>(expert_first_token_offset[expert + 1]);
    if (end - first >= 4) {
      if ((row - first) % 2 != 0) {
        return;
      }
      second_row = row + 1 < end;
    }
  }
  const int k_lane = threadIdx.x % kKLanes;
  const int source_row = permuted_row_to_source_row ? permuted_row_to_source_row[row] % num_rows : row;
  const T* row_act = act + static_cast<int64_t>(source_row) * reduction_size;
  const int second_source_row = second_row
                                    ? (permuted_row_to_source_row ? permuted_row_to_source_row[row + 1] % num_rows : row + 1)
                                    : source_row;
  const T* second_act = act + static_cast<int64_t>(second_source_row) * reduction_size;
  const uint8_t* expert_weight = weight + static_cast<int64_t>(expert) * weight_expert_stride;
  const uint8_t* expert_scales = block_scales + static_cast<int64_t>(expert) * scale_expert_stride;
  const float global_scale = global_scales[expert];
  const T* expert_bias = EnableBias ? bias + static_cast<int64_t>(expert) * output_columns : nullptr;

  float accumulators[ReuseExpertRows ? 2 : 1][2] = {};
  for (int reduction_column = k_lane * kBlockSize;
       column < output_columns && reduction_column < reduction_size;
       reduction_column += kKLanes * kBlockSize) {
    uint2 packed = *reinterpret_cast<const uint2*>(
        expert_weight + static_cast<int64_t>(column) * (reduction_size / 2) + reduction_column / 2);
    constexpr int kScaleGroupSize = IsMxfp4 ? 32 : kBlockSize;
    const uint8_t scale_code =
        expert_scales[static_cast<int64_t>(column) * (reduction_size / kScaleGroupSize) +
                      reduction_column / kScaleGroupSize];
    const T scale = static_cast<T>((IsMxfp4 ? DecodeE8M0(scale_code) : DecodeE4M3Fn<NativeScale>(scale_code)) *
                                   global_scale);
    alignas(4) T scale_pair[2] = {scale, scale};
    alignas(16) T activations[kBlockSize];
    reinterpret_cast<uint4*>(activations)[0] = reinterpret_cast<const uint4*>(row_act + reduction_column)[0];
    reinterpret_cast<uint4*>(activations)[1] = reinterpret_cast<const uint4*>(row_act + reduction_column)[1];
    alignas(16) T second_activations[kBlockSize];
    if constexpr (ReuseExpertRows) {
      if (second_row) {
        reinterpret_cast<uint4*>(second_activations)[0] = reinterpret_cast<const uint4*>(second_act + reduction_column)[0];
        reinterpret_cast<uint4*>(second_activations)[1] = reinterpret_cast<const uint4*>(second_act + reduction_column)[1];
      }
    }
    alignas(4) T decoded[kBlockSize];
    fiv::Fp4I2FConverter<T>::template convert<kBlockSize>(&packed, decoded);
#pragma unroll
    for (int pair = 0; pair < kBlockSize / 2; ++pair) {
      reinterpret_cast<PackedT*>(decoded)[pair] =
          __hmul2(reinterpret_cast<const PackedT*>(decoded)[pair], *reinterpret_cast<const PackedT*>(scale_pair));
      accumulators[0][0] += static_cast<float>(decoded[pair * 2]) * static_cast<float>(activations[pair * 2]);
      accumulators[0][1] += static_cast<float>(decoded[pair * 2 + 1]) * static_cast<float>(activations[pair * 2 + 1]);
      if constexpr (ReuseExpertRows) {
        if (second_row) {
          accumulators[1][0] += static_cast<float>(decoded[pair * 2]) * static_cast<float>(second_activations[pair * 2]);
          accumulators[1][1] += static_cast<float>(decoded[pair * 2 + 1]) * static_cast<float>(second_activations[pair * 2 + 1]);
        }
      }
    }
  }

  float accumulator = accumulators[0][0] + accumulators[0][1];
#pragma unroll
  for (int offset = kKLanes / 2; offset > 0; offset /= 2) {
    accumulator += __shfl_xor_sync(kFullMask, accumulator, offset, kKLanes);
  }
  const float paired_accumulator = __shfl_xor_sync(kFullMask, accumulator, kKLanes);
  if (k_lane == 0 && column < output_columns && column % 2 == 0) {
    StoreMoeGemvFp4Pair<T, FusedSwiGlu, EnableBias>(
        accumulator, paired_accumulator, expert_bias, out, row, column, output_columns, expert, activation_params);
  }
  if constexpr (ReuseExpertRows) {
    if (second_row) {
      float second_accumulator = accumulators[1][0] + accumulators[1][1];
#pragma unroll
      for (int offset = kKLanes / 2; offset > 0; offset /= 2) {
        second_accumulator += __shfl_xor_sync(kFullMask, second_accumulator, offset, kKLanes);
      }
      const float second_paired = __shfl_xor_sync(kFullMask, second_accumulator, kKLanes);
      if (k_lane == 0 && column < output_columns && column % 2 == 0) {
        StoreMoeGemvFp4Pair<T, FusedSwiGlu, EnableBias>(
            second_accumulator, second_paired, expert_bias, out, row + 1, column, output_columns, expert, activation_params);
      }
    }
  }
#endif
}

bool Fp4MoeGemvSupportsNativeScale() {
#if defined(ORT_CUDA_TYPE_HELPER_HAS_FP8)
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  int sm_major = 0;
  if (cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || sm_major < 9) {
    (void)cudaGetLastError();
    return false;
  }
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(
          &attributes, MoeGemvFp4RawKPackedKernel<half, false, false, 4, false, true>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return attributes.binaryVersion >= 90 && attributes.ptxVersion >= 90;
#else
  return false;
#endif
}

bool Fp4MoeGemvKernelUsesNativeScale(const void* kernel) {
  return kernel == reinterpret_cast<const void*>(MoeGemvFp4RawKPackedKernel<half, false, false, 4, false, true>) ||
         kernel == reinterpret_cast<const void*>(MoeGemvFp4RawKPackedKernel<half, false, false, 8, false, true>) ||
         kernel == reinterpret_cast<const void*>(MoeGemvFp4RawKPackedKernel<__nv_bfloat16, false, false, 4, false, true>) ||
         kernel == reinterpret_cast<const void*>(MoeGemvFp4RawKPackedKernel<__nv_bfloat16, false, false, 8, false, true>);
}

// ---------------------------------------------------------------------------------------------
// Decode-specialised NVFP4 GEMV for the row-major [E, N, K/2] layout (small expanded row counts).
//
// MoeGemvFp4RawKPackedKernel above issues 8-byte weight loads and re-reads/decodes the activation row
// for every 16-element block, which leaves the decode shapes issue/latency bound. This kernel streams the
// weights straight from global memory into registers with 128-bit loads, keeps several K tiles in flight,
// decodes FP4 in registers and stages the activation row once per CTA in shared memory as FP32.
//
// It reproduces MoeGemvFp4RawKPackedKernel's floating-point summation order exactly, so the results are
// bit-identical: K lane L = block (16 elements) % KLanes keeps separate even/odd-element accumulators over
// its blocks, a lane total is acc_even + acc_odd, and lane totals are combined by an xor tree over
// KLanes / 2, ..., 1. Here one thread owns the lane pair (2j, 2j + 1) of two adjacent columns: one 16-byte
// load covers the two blocks, the xor-tree steps over lane distances KLanes / 2 .. 2 become shuffles
// between the KLanes / 2 threads of a column, and the last step (lane distance 1) is an in-thread add.
template <typename T>
__device__ __forceinline__ float PackedLowToFloat(uint32_t word) {
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(word & 0xffffu)));
  } else {
    return __uint_as_float(word << 16);
  }
}

template <typename T>
__device__ __forceinline__ float PackedHighToFloat(uint32_t word) {
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(word >> 16)));
  } else {
    return __uint_as_float(word & 0xffff0000u);
  }
}

__device__ __forceinline__ uint4 LoadWeightStreaming(const void* ptr) {
  uint4 value;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
      : "l"(ptr));
  return value;
}

// The activation row is staged as FP32 in shared memory and must fit the default 48 KiB limit.
static constexpr int kDecodeMaxK = 8192;
// Default enablement (ORT_FP4_GEMV_DECODE_KERNEL=1) is restricted to the H200-measured decode envelope:
// SM90, up to 64 expanded rows, N and K up to 3072, and verified table-free scale eligibility
// (|global_scale| * 448 < 3.98). Set ORT_FP4_GEMV_DECODE_KERNEL=2 to opt into the full kernel envelope
// (SM90+, up to 80 expanded rows, K <= 8192, any even N, and the generic Fp4I2FConverter scale fallback).
static constexpr int kDecodeDefaultMaxN = 3072;
static constexpr int kDecodeDefaultMaxK = 3072;
static constexpr int64_t kDecodeDefaultMaxExpandedRows = 64;
// Tiling of the two KLanes variants (KLanes = 8 for K > 1024, 4 otherwise): warps per CTA, K tiles per
// prefetch batch and the min-blocks-per-SM hint that caps registers. Tuned on H200 for the Qwen3.8 FC1
// (N=1280, K=2560, fused SwiGLU) and FC2 (N=2560, K=640) shapes at 10 expanded rows.
static constexpr int kDecodeK8Warps = 2;
static constexpr int kDecodeK8Batch = 2;
static constexpr int kDecodeK8MinBlocks = 2;
static constexpr int kDecodeK4Warps = 2;
static constexpr int kDecodeK4Batch = 2;
static constexpr int kDecodeK4MinBlocks = 4;
// Rows beyond this use the KPacked kernel, which amortizes less per-row work as the grid grows.
static constexpr int64_t kDecodeMaxExpandedRows = 80;

// Table-free decode: place the three e2m1 magnitude bits (e1 e0 m) at the lowest exponent bits and the
// top mantissa bit of T and the sign at bit 15. The result is fp4_value * 2^-126 for bf16 and
// fp4_value * 2^-14 for fp16 (denormal for e == 0), so multiplying by block_scale * 2^126 (resp. 2^14)
// gives exactly T(fp4_value * block_scale) with a single rounding. Returns the pairs {nibble j, nibble
// j + 4} for j = 0..3.
template <typename T>
__device__ __forceinline__ void Fp4WordToRaw(uint32_t word, uint32_t (&raw)[4]) {
  if constexpr (std::is_same_v<T, half>) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t nibbles = word >> (4 * j);
      raw[j] = ((nibbles & 0x00070007u) << 9) | ((nibbles & 0x00080008u) << 12);
    }
  } else {
    const uint32_t upper = word >> 8;
    raw[0] = ((word & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    raw[1] = ((word & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
    raw[2] = ((upper & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    raw[3] = ((upper & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
  }
}

// {2^126, 2^126} in bf16 and {2^14, 2^14} in fp16.
// A function rather than a variable template: Windows nvcc rejects __device__ variable templates with const type.
template <typename T>
__device__ __forceinline__ constexpr uint32_t Fp4RawRescale() {
  return std::is_same_v<T, half> ? 0x74007400u : 0x7E807E80u;
}

// Activation unit (32 elements = one lane pair's K slice of a tile) stride in shared memory: 36 floats =
// 9 float4 chunks, so the threads of a warp that read different units hit distinct banks.
static constexpr int kDecodeActUnitStride = 36;
// Every thread owns two adjacent columns, so the SwiGLU pair (n, n + 1) stays inside a thread.
static constexpr int kDecodeColsPerThread = 2;

template <typename T>
using PackedPairT = std::conditional_t<std::is_same_v<T, half>, half2, __nv_bfloat162>;

// Accumulates the 32 products of one weight vector per column. chain[c][lane * 2 + parity] is the
// accumulator of the lane (0: elements 0..15, 1: elements 16..31) and element parity. `decode(c, w, pairs)`
// yields the four packed pairs {element j, element j + 4} of 32-bit weight word w of column c; each
// activation chunk is read from shared memory once for all columns.
template <typename T, typename DecodeFn>
__device__ __forceinline__ void FmaWeightVector(const float* act, float (&chain)[kDecodeColsPerThread][4],
                                                DecodeFn decode) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t decoded_pairs[kDecodeColsPerThread][4];
#pragma unroll
    for (int c = 0; c < kDecodeColsPerThread; ++c) {
      decode(c, w, decoded_pairs[c]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // Elements 8w + 4h .. 8w + 4h + 3 are float4 chunk 2w + h of the unit.
      const float4 a = *reinterpret_cast<const float4*>(act + (2 * w + h) * 4);
      const float activations[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int c = 0; c < kDecodeColsPerThread; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float decoded = h == 0 ? PackedLowToFloat<T>(decoded_pairs[c][i])
                                       : PackedHighToFloat<T>(decoded_pairs[c][i]);
          chain[c][(w / 2) * 2 + (i & 1)] += decoded * activations[i];
        }
      }
    }
  }
}

// Block scales of the two blocks of one vector: scale_rounded = T(e4m3 * global_scale), packed
// {block A, block B} in T.
template <typename T>
__device__ __forceinline__ uint32_t RoundedScalePair(uint32_t scale_code, float global_scale) {
  uint32_t half_pair;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(half_pair) : "h"(static_cast<uint16_t>(scale_code)));
  const float scale_a = __half2float(__ushort_as_half(static_cast<uint16_t>(half_pair & 0xffffu))) * global_scale;
  const float scale_b = __half2float(__ushort_as_half(static_cast<uint16_t>(half_pair >> 16))) * global_scale;
  if constexpr (std::is_same_v<T, half>) {
    const half2 rounded = __floats2half2_rn(scale_a, scale_b);
    return *reinterpret_cast<const uint32_t*>(&rounded);
  } else {
    const __nv_bfloat162 rounded = __floats2bfloat162_rn(scale_a, scale_b);
    return *reinterpret_cast<const uint32_t*>(&rounded);
  }
}

// Operands of one weight vector per column, passed by value to the out-of-line generic decode so the
// caller's register-resident arrays are never address-taken.
struct DecodeVectorState {
  uint4 packed[kDecodeColsPerThread];
  uint32_t scale_codes[kDecodeColsPerThread];
  float chain[kDecodeColsPerThread][4];
};

// Generic decode (any T, any block scale): the Fp4I2FConverter path of the KPacked kernel.
template <typename T>
__device__ __noinline__ DecodeVectorState AccumulateWeightVectorGeneric(DecodeVectorState state, float global_scale,
                                                                        const float* act) {
  uint32_t scale_rounded[kDecodeColsPerThread];
#pragma unroll
  for (int c = 0; c < kDecodeColsPerThread; ++c) {
    scale_rounded[c] = RoundedScalePair<T>(state.scale_codes[c], global_scale);
  }
  FmaWeightVector<T>(act, state.chain, [&](int c, int w, uint32_t (&decoded_pairs)[4]) {
    uint32_t word_copy = (&state.packed[c].x)[w];
    alignas(4) T decoded[8];
    fiv::Fp4I2FConverter<T>::template convert<8>(&word_copy, decoded);
    const uint32_t scale_splat = __byte_perm(scale_rounded[c], scale_rounded[c], (w / 2) ? 0x3232 : 0x1010);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      reinterpret_cast<PackedPairT<T>*>(decoded)[p] = __hmul2(reinterpret_cast<const PackedPairT<T>*>(decoded)[p],
                                                              *reinterpret_cast<const PackedPairT<T>*>(&scale_splat));
    }
    const uint16_t* bits = reinterpret_cast<const uint16_t*>(decoded);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      decoded_pairs[j] = static_cast<uint32_t>(bits[j]) | (static_cast<uint32_t>(bits[j + 4]) << 16);
    }
  });
  return state;
}

// Fast path: valid when every block scale is below 4 (|global_scale| * 448 < 3.98), so that the rescaled
// block scale (block_scale * 2^126 in bf16, * 2^14 in fp16) stays finite.
template <typename T>
__device__ __forceinline__ void AccumulateWeightVector(
    const uint4 (&packed)[kDecodeColsPerThread], const uint32_t (&scale_codes)[kDecodeColsPerThread],
    float global_scale, bool fast_scales, const float* act, float (&chain)[kDecodeColsPerThread][4]) {
  if (fast_scales) {
    uint32_t scale_raw[kDecodeColsPerThread][2];
#pragma unroll
    for (int c = 0; c < kDecodeColsPerThread; ++c) {
      const uint32_t rounded_bits = RoundedScalePair<T>(scale_codes[c], global_scale);
      const uint32_t raw_rescale = Fp4RawRescale<T>();
      const PackedPairT<T> shifted = __hmul2(*reinterpret_cast<const PackedPairT<T>*>(&rounded_bits),
                                             *reinterpret_cast<const PackedPairT<T>*>(&raw_rescale));
      const uint32_t shifted_bits = *reinterpret_cast<const uint32_t*>(&shifted);
      scale_raw[c][0] = __byte_perm(shifted_bits, shifted_bits, 0x1010);
      scale_raw[c][1] = __byte_perm(shifted_bits, shifted_bits, 0x3232);
    }
    FmaWeightVector<T>(act, chain, [&](int c, int w, uint32_t (&decoded_pairs)[4]) {
      uint32_t raw[4];
      Fp4WordToRaw<T>((&packed[c].x)[w], raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const PackedPairT<T> product = __hmul2(*reinterpret_cast<const PackedPairT<T>*>(&raw[j]),
                                               *reinterpret_cast<const PackedPairT<T>*>(&scale_raw[c][w / 2]));
        decoded_pairs[j] = *reinterpret_cast<const uint32_t*>(&product);
      }
    });
    return;
  }
  DecodeVectorState state;
#pragma unroll
  for (int c = 0; c < kDecodeColsPerThread; ++c) {
    state.packed[c] = packed[c];
    state.scale_codes[c] = scale_codes[c];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      state.chain[c][q] = chain[c][q];
    }
  }
  state = AccumulateWeightVectorGeneric<T>(state, global_scale, act);
#pragma unroll
  for (int c = 0; c < kDecodeColsPerThread; ++c) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      chain[c][q] = state.chain[c][q];
    }
  }
}

// Expert-grouped Tensor-Core MMA (m16n8k16, BF16 inputs, FP32 accum) NVFP4 decode & prefill kernels for row-major [E, N, K/2].
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ uint4 LoadWeightU4Streaming(const void* ptr) {
  uint4 value;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
      : "l"(ptr));
  return value;
}

__device__ __forceinline__ uint32_t LoadWeightU32Streaming(const void* ptr) {
  uint32_t value;
  asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
  return value;
}

__device__ __forceinline__ uint2 LoadWeightU2Streaming(const void* ptr) {
  uint2 value;
  asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(ptr));
  return value;
}

__device__ __forceinline__ uint32_t DecodeNvfp4ByteBf16x2(uint32_t b, uint32_t scale_splat_bf16x2) {
  uint32_t bits;
#if defined(__CUDACC_VER_MAJOR__) &&                                                            \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && \
    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) &&                                        \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL))
  // Native Blackwell SM120a/SM120f E2M1x2 -> BF16x2 hardware conversion (1 instruction vs 7 ALU/PRMT).
  asm("{\n"
      ".reg .b8 b8;\n"
      "cvt.u8.u32 b8, %1;\n"
      "cvt.rn.bf16x2.e2m1x2 %0, b8;\n"
      "}\n"
      : "=r"(bits)
      : "r"(b));
#else
  const uint32_t mag_sel = b & 0x77u;
  const uint32_t hi2 = __byte_perm(0x3F3F3F00u, 0x40404040u, mag_sel);
  const uint32_t lo2 = __byte_perm(0xC0800000u, 0xC0804000u, mag_sel);
  bits = __byte_perm(lo2, hi2, 0x5140u) | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
#endif
  const __nv_bfloat162 prod = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&bits),
                                      *reinterpret_cast<const __nv_bfloat162*>(&scale_splat_bf16x2));
  return *reinterpret_cast<const uint32_t*>(&prod);
}

__device__ __forceinline__ void MmaNvfp4Bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void AccumNvfp4WordPair(
    float (&acc)[4], uint32_t we_word, uint32_t wo_word, uint32_t se_splat, uint32_t so_splat, const uint4& b_vec) {
  const uint32_t e0 = DecodeNvfp4ByteBf16x2(we_word & 0xFFu, se_splat);
  const uint32_t o0 = DecodeNvfp4ByteBf16x2(wo_word & 0xFFu, so_splat);
  const uint32_t e1 = DecodeNvfp4ByteBf16x2((we_word >> 8) & 0xFFu, se_splat);
  const uint32_t o1 = DecodeNvfp4ByteBf16x2((wo_word >> 8) & 0xFFu, so_splat);
  MmaNvfp4Bf16(acc, e0, o0, e1, o1, b_vec.x, b_vec.y);

  const uint32_t e2 = DecodeNvfp4ByteBf16x2((we_word >> 16) & 0xFFu, se_splat);
  const uint32_t o2 = DecodeNvfp4ByteBf16x2((wo_word >> 16) & 0xFFu, so_splat);
  const uint32_t e3 = DecodeNvfp4ByteBf16x2((we_word >> 24) & 0xFFu, se_splat);
  const uint32_t o3 = DecodeNvfp4ByteBf16x2((wo_word >> 24) & 0xFFu, so_splat);
  MmaNvfp4Bf16(acc, e2, o2, e3, o3, b_vec.z, b_vec.w);
}
#endif

// Zero-barrier Software-Pipelined Warp-K-Split (KW=4 warps, MT*16 cols/CTA, kStepK=128 via LDG.128
// + exact zero-idle warp tail split for K % 512 == 256 or 128) Tensor-Core NVFP4 decode kernel.
template <bool FusedSwiGlu, bool EnableBias, int MT = 2>
__global__ void __launch_bounds__(128, (MT == 1) ? 5 : 3) MoeGemvTcNvfp4RowMajorKernel(
    const __nv_bfloat16* act, const uint8_t* weight, const uint8_t* block_scales, const float* global_scales,
    const __nv_bfloat16* bias, __nv_bfloat16* out,
    const int64_t* expert_first_token_offset, const int* permuted_row_to_expert, int num_experts,
    int64_t weight_expert_stride, int64_t scale_expert_stride, int n, int k,
    cutlass_kernels::ActivationParams activation_params,
    const int* permuted_row_to_source_row, int num_rows, int expanded_num_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  // Programmatic dependent launch, as in MoeGemvFp4DecodeKernel: FC1 waits for the routing kernel, then lets FC2 start.
  // FC2 reads the expert maps and its first weights before it waits for the FC1 output.
  if constexpr (FusedSwiGlu) onnxruntime::cuda::GridWait();
  onnxruntime::cuda::GridLaunchDependents();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  // Compact early exit: total chunks c0 + c1 <= active_pairs, and permuted_row_to_expert[i] < 0 for i >= active_pairs.
  const int cid = static_cast<int>(blockIdx.y);
  if (cid >= expanded_num_rows || __ldg(&permuted_row_to_expert[cid]) < 0) {
    return;
  }

  // Compact discovery of 8-route expert chunk leaders across expanded_num_rows <= 64
  const int e0 = (lane < expanded_num_rows) ? __ldg(&permuted_row_to_expert[lane]) : -1;
  const int e1 = (32 + lane < expanded_num_rows) ? __ldg(&permuted_row_to_expert[32 + lane]) : -1;
  const int p0 = __shfl_up_sync(0xffffffffu, e0, 1);
  const int e0_last = __shfl_sync(0xffffffffu, e0, 31);
  const int p1 = __shfl_up_sync(0xffffffffu, e1, 1);
  const uint32_t s0 = __ballot_sync(0xffffffffu, e0 >= 0 && (lane == 0 || e0 != p0));
  const uint32_t s1 = __ballot_sync(0xffffffffu, e1 >= 0 && e1 != (lane == 0 ? e0_last : p1));
  const int last_s0 = s0 ? (31 - __clz(s0)) : 0;
  const uint32_t low_mask = (2u << lane) - 1u;
  const int f0 = (s0 & low_mask) ? (31 - __clz(s0 & low_mask)) : 0;
  const int f1 = (s1 & low_mask) ? (31 - __clz(s1 & low_mask)) : last_s0;
  const uint32_t m0 = __ballot_sync(0xffffffffu, e0 >= 0 && (((lane - f0) & 7) == 0));
  const uint32_t m1 = __ballot_sync(0xffffffffu, e1 >= 0 && (((lane - f1) & 7) == 0));
  const int c0 = __popc(m0);
  const int c1 = __popc(m1);
  if (cid >= c0 + c1) {
    return;
  }
  uint32_t pos = 0;
  if (cid < c0) {
    asm("fns.b32 %0, %1, 0, %2;\n" : "=r"(pos) : "r"(m0), "r"(cid + 1));
  } else {
    asm("fns.b32 %0, %1, 0, %2;\n" : "=r"(pos) : "r"(m1), "r"(cid - c0 + 1));
    pos += 32;
  }
  const int row0 = static_cast<int>(pos);
  const int expert = __ldg(&permuted_row_to_expert[row0]);
  if (expert < 0 || expert >= num_experts) {
    return;
  }
  const int64_t last = expert_first_token_offset[expert + 1];
  const int routes = (last - row0) < 8 ? static_cast<int>(last - row0) : 8;

  const int g = lane >> 2;
  const int t = lane & 3;
  const int cta_col_base = static_cast<int>(blockIdx.x) * (MT * 16);
  const int64_t w_row_bytes = k >> 1;
  const int64_t s_row_bytes = k >> 4;
  const uint8_t* exp_w = weight + static_cast<int64_t>(expert) * weight_expert_stride;
  const uint8_t* exp_s = block_scales + static_cast<int64_t>(expert) * scale_expert_stride;
  const float global_scale = global_scales[expert];

  const uint8_t* we_base[MT];
  const uint8_t* wo_base[MT];
  const uint8_t* se_base[MT];
  const uint8_t* so_base[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int col_e = cta_col_base + m * 16 + 2 * g;
    const int col_o = col_e + 1;
    we_base[m] = exp_w + col_e * w_row_bytes;
    wo_base[m] = exp_w + col_o * w_row_bytes;
    se_base[m] = exp_s + col_e * s_row_bytes;
    so_base[m] = exp_s + col_o * s_row_bytes;
  }

  const int g_act = g < routes ? g : (routes - 1);
  const int route_idx = row0 + g_act;
  const int src_row = permuted_row_to_source_row ? (permuted_row_to_source_row[route_idx] % num_rows) : route_idx;
  const __nv_bfloat16* act_row = act + static_cast<int64_t>(src_row) * k;

  float acc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[m][i] = 0.f;
  }

  const int num_k128 = k >> 7;
  const int full_k128 = num_k128 & ~3;  // Multiple of 4 so all 4 warps run identical k128 iterations
  const int rem_k128 = num_k128 & 3;

  if (full_k128 > 0) {
    int k128 = warp_id;
    uint4 cur_we[MT], cur_wo[MT];
    uint16_t cur_se[MT], cur_so[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      cur_we[m] = LoadWeightU4Streaming(we_base[m] + k128 * 64 + t * 16);
      cur_wo[m] = LoadWeightU4Streaming(wo_base[m] + k128 * 64 + t * 16);
      cur_se[m] = __ldg(reinterpret_cast<const uint16_t*>(se_base[m] + k128 * 8 + t * 2));
      cur_so[m] = __ldg(reinterpret_cast<const uint16_t*>(so_base[m] + k128 * 8 + t * 2));
    }
    if constexpr (!FusedSwiGlu) onnxruntime::cuda::GridWait();

#pragma unroll 1
    for (; k128 < full_k128; k128 += 4) {
      const int nxt = k128 + 4;
      uint4 nxt_we[MT], nxt_wo[MT];
      uint16_t nxt_se[MT], nxt_so[MT];
      if (nxt < full_k128) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          nxt_we[m] = LoadWeightU4Streaming(we_base[m] + nxt * 64 + t * 16);
          nxt_wo[m] = LoadWeightU4Streaming(wo_base[m] + nxt * 64 + t * 16);
          nxt_se[m] = __ldg(reinterpret_cast<const uint16_t*>(se_base[m] + nxt * 8 + t * 2));
          nxt_so[m] = __ldg(reinterpret_cast<const uint16_t*>(so_base[m] + nxt * 8 + t * 2));
        }
      } else {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          nxt_we[m] = make_uint4(0u, 0u, 0u, 0u);
          nxt_wo[m] = make_uint4(0u, 0u, 0u, 0u);
          nxt_se[m] = 0u;
          nxt_so[m] = 0u;
        }
      }

      const uint4* act_u4 = reinterpret_cast<const uint4*>(act_row + k128 * 128 + t * 32);
      const uint4 b0 = act_u4[0];
      const uint4 b1 = act_u4[1];
      const uint4 b2 = act_u4[2];
      const uint4 b3 = act_u4[3];

#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t se_pair = RoundedScalePair<__nv_bfloat16>(cur_se[m], global_scale);
        const uint32_t so_pair = RoundedScalePair<__nv_bfloat16>(cur_so[m], global_scale);
        AccumNvfp4WordPair(acc[m], cur_we[m].x, cur_wo[m].x, __byte_perm(se_pair, se_pair, 0x1010u), __byte_perm(so_pair, so_pair, 0x1010u), b0);
        AccumNvfp4WordPair(acc[m], cur_we[m].y, cur_wo[m].y, __byte_perm(se_pair, se_pair, 0x1010u), __byte_perm(so_pair, so_pair, 0x1010u), b1);
        AccumNvfp4WordPair(acc[m], cur_we[m].z, cur_wo[m].z, __byte_perm(se_pair, se_pair, 0x3232u), __byte_perm(so_pair, so_pair, 0x3232u), b2);
        AccumNvfp4WordPair(acc[m], cur_we[m].w, cur_wo[m].w, __byte_perm(se_pair, se_pair, 0x3232u), __byte_perm(so_pair, so_pair, 0x3232u), b3);
        cur_we[m] = nxt_we[m];
        cur_wo[m] = nxt_wo[m];
        cur_se[m] = nxt_se[m];
        cur_so[m] = nxt_so[m];
      }
    }
  }

  // Zero-idle warp tail split for remaining 1..3 k128 blocks (e.g. K=2304 -> rem_k128=2 -> 1 k64/warp;
  // K=1152 -> rem_k128=1 -> 1 k32/warp)!
  if constexpr (!FusedSwiGlu) onnxruntime::cuda::GridWait();
  if (rem_k128 == 2) {
    const int k64 = (full_k128 << 1) + warp_id;
    const uint4* act_u4 = reinterpret_cast<const uint4*>(act_row + k64 * 64 + t * 16);
    const uint4 b0 = act_u4[0];
    const uint4 b1 = act_u4[1];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint2 we = LoadWeightU2Streaming(we_base[m] + k64 * 32 + t * 8);
      const uint2 wo = LoadWeightU2Streaming(wo_base[m] + k64 * 32 + t * 8);
      const uint32_t se_code = __ldg(se_base[m] + k64 * 4 + t);
      const uint32_t so_code = __ldg(so_base[m] + k64 * 4 + t);
      const uint32_t sc_pair = RoundedScalePair<__nv_bfloat16>(se_code | (so_code << 8), global_scale);
      const uint32_t se_splat = __byte_perm(sc_pair, sc_pair, 0x1010u);
      const uint32_t so_splat = __byte_perm(sc_pair, sc_pair, 0x3232u);
      AccumNvfp4WordPair(acc[m], we.x, wo.x, se_splat, so_splat, b0);
      AccumNvfp4WordPair(acc[m], we.y, wo.y, se_splat, so_splat, b1);
    }
  } else if (rem_k128 == 1) {
    const int k32 = (full_k128 << 2) + warp_id;
    const uint4 b0 = *reinterpret_cast<const uint4*>(act_row + k32 * 32 + t * 8);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint32_t we = LoadWeightU32Streaming(we_base[m] + k32 * 16 + t * 4);
      const uint32_t wo = LoadWeightU32Streaming(wo_base[m] + k32 * 16 + t * 4);
      const uint32_t se_code = __ldg(se_base[m] + k32 * 2 + (t >> 1));
      const uint32_t so_code = __ldg(so_base[m] + k32 * 2 + (t >> 1));
      const uint32_t sc_pair = RoundedScalePair<__nv_bfloat16>(se_code | (so_code << 8), global_scale);
      const uint32_t se_splat = __byte_perm(sc_pair, sc_pair, 0x1010u);
      const uint32_t so_splat = __byte_perm(sc_pair, sc_pair, 0x3232u);
      AccumNvfp4WordPair(acc[m], we, wo, se_splat, so_splat, b0);
    }
  } else if (rem_k128 == 3) {
    const int k128 = full_k128 + warp_id;
    if (k128 < num_k128) {
      const uint4* act_u4 = reinterpret_cast<const uint4*>(act_row + k128 * 128 + t * 32);
      const uint4 b0 = act_u4[0], b1 = act_u4[1], b2 = act_u4[2], b3 = act_u4[3];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint4 we = LoadWeightU4Streaming(we_base[m] + k128 * 64 + t * 16);
        const uint4 wo = LoadWeightU4Streaming(wo_base[m] + k128 * 64 + t * 16);
        const uint16_t se = __ldg(reinterpret_cast<const uint16_t*>(se_base[m] + k128 * 8 + t * 2));
        const uint16_t so = __ldg(reinterpret_cast<const uint16_t*>(so_base[m] + k128 * 8 + t * 2));
        const uint32_t se_pair = RoundedScalePair<__nv_bfloat16>(se, global_scale);
        const uint32_t so_pair = RoundedScalePair<__nv_bfloat16>(so, global_scale);
        AccumNvfp4WordPair(acc[m], we.x, wo.x, __byte_perm(se_pair, se_pair, 0x1010u), __byte_perm(so_pair, so_pair, 0x1010u), b0);
        AccumNvfp4WordPair(acc[m], we.y, wo.y, __byte_perm(se_pair, se_pair, 0x1010u), __byte_perm(so_pair, so_pair, 0x1010u), b1);
        AccumNvfp4WordPair(acc[m], we.z, wo.z, __byte_perm(se_pair, se_pair, 0x3232u), __byte_perm(so_pair, so_pair, 0x3232u), b2);
        AccumNvfp4WordPair(acc[m], we.w, wo.w, __byte_perm(se_pair, se_pair, 0x3232u), __byte_perm(so_pair, so_pair, 0x3232u), b3);
      }
    }
  }

  __shared__ float s_red[4][MT * 16][9];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    s_red[warp_id][m * 16 + 2 * g + 0][2 * t + 0] = acc[m][0];
    s_red[warp_id][m * 16 + 2 * g + 0][2 * t + 1] = acc[m][1];
    s_red[warp_id][m * 16 + 2 * g + 1][2 * t + 0] = acc[m][2];
    s_red[warp_id][m * 16 + 2 * g + 1][2 * t + 1] = acc[m][3];
  }
  __syncthreads();

  const __nv_bfloat16* expert_bias = EnableBias ? (bias + static_cast<int64_t>(expert) * n) : nullptr;
  for (int idx = tid; idx < (MT * 8 * 8); idx += 128) {
    const int r_loc = idx / (MT * 8);
    const int pair_idx = idx - r_loc * (MT * 8);
    if (r_loc < routes) {
      const int c_even = cta_col_base + 2 * pair_idx;
      const float g_sum = s_red[0][2 * pair_idx][r_loc] + s_red[1][2 * pair_idx][r_loc] +
                          s_red[2][2 * pair_idx][r_loc] + s_red[3][2 * pair_idx][r_loc];
      const float u_sum = s_red[0][2 * pair_idx + 1][r_loc] + s_red[1][2 * pair_idx + 1][r_loc] +
                          s_red[2][2 * pair_idx + 1][r_loc] + s_red[3][2 * pair_idx + 1][r_loc];
      StoreMoeGemvFp4Pair<__nv_bfloat16, FusedSwiGlu, EnableBias>(
          g_sum, u_sum, expert_bias, out, row0 + r_loc, c_even, n, expert, activation_params);
    }
  }
#endif
}

// Persistent form of MoeGemvTcNvfp4RowMajorKernel for K % 512 == 0 with the same arithmetic. The work is one item per
// (chunk of up to 8 routes of an expert, tile of MT * 16 columns). Only the device knows how many chunks a decode step
// has, so a grid with a block per possible item is mostly empty blocks. Here the grid holds one wave of blocks, each of
// which walks every gridDim.x-th item and loads the first weights of its next item while it computes the last step of
// the current one. A step of one request has up to 64 routes, one of several requests up to 512.
static constexpr int kDecodeRoutes = 64;
static constexpr int kMultiRequestRoutes = 512;
template <bool FusedSwiGlu, bool EnableBias, int MaxRoutes = kDecodeRoutes, int MT = 2>
__global__ void __launch_bounds__(128, 4) MoeGemvTcNvfp4PersistentKernel(
    const __nv_bfloat16* act, const uint8_t* weight, const uint8_t* block_scales, const float* global_scales,
    const __nv_bfloat16* bias, __nv_bfloat16* out,
    const int64_t* expert_first_token_offset, const int* permuted_row_to_expert, int num_experts,
    int64_t weight_expert_stride, int64_t scale_expert_stride, int n, int k,
    cutlass_kernels::ActivationParams activation_params,
    const int* permuted_row_to_source_row, int num_rows, int expanded_num_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int kRoutesPerChunk = 8;
  struct Chunk {
    int first_route;
    int routes;
    int expert;
    float global_scale;
  };
  __shared__ Chunk s_chunks[MaxRoutes];
  __shared__ int s_source_row[MaxRoutes];
  // A padding of the routes would avoid bank conflicts of the sums, but the kernel is 2% slower with it on SM 12.0.
  __shared__ float s_red[2][4][MT * 16][kRoutesPerChunk];

  // Programmatic dependent launch, as in MoeGemvFp4DecodeKernel: FC1 waits for the routing kernel, then lets FC2 start.
  // FC2 reads the expert maps and its first weights before it waits for the FC1 output.
  if constexpr (FusedSwiGlu) onnxruntime::cuda::GridWait();
  onnxruntime::cuda::GridLaunchDependents();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  // Routes are sorted by expert and followed by -1. A chunk starts at every 8th route of an expert.
  __shared__ int s_leader_count[4];
  int chunk_count = 0;
#pragma unroll 1
  for (int first = 0; first < min(MaxRoutes, expanded_num_rows); first += 128) {
    const int route = first + tid;
    const int expert_of_route = route < expanded_num_rows ? permuted_row_to_expert[route] : -1;
    const bool valid = expert_of_route >= 0 && expert_of_route < num_experts;
    int64_t expert_begin = 0, expert_end = 0;
    float global_scale_of_route = 0.0f;
    if (valid) {
      expert_begin = expert_first_token_offset[expert_of_route];
      expert_end = expert_first_token_offset[expert_of_route + 1];
      global_scale_of_route = global_scales[expert_of_route];
      s_source_row[route] = permuted_row_to_source_row ? permuted_row_to_source_row[route] % num_rows : route;
    }
    const bool leads = valid && ((route - static_cast<int>(expert_begin)) % kRoutesPerChunk) == 0;
    const uint32_t leaders = __ballot_sync(0xffffffffu, leads);
    if (lane == 0) s_leader_count[warp_id] = __popc(leaders);
    __syncthreads();
    int index = chunk_count + __popc(leaders & ((1u << lane) - 1u));
#pragma unroll
    for (int w = 0; w < (MaxRoutes < 128 ? MaxRoutes / 32 : 4); ++w) {
      if (w < warp_id) index += s_leader_count[w];
      chunk_count += s_leader_count[w];
    }
    if (leads) {
      s_chunks[index] = Chunk{route, min(kRoutesPerChunk, static_cast<int>(expert_end) - route), expert_of_route,
                              global_scale_of_route};
    }
    __syncthreads();
  }

  const int tiles = n / (MT * 16);
  const int items = chunk_count * tiles;
  const int steps = k >> 7;  // a multiple of 4: every warp runs steps / 4 steps of 128 inputs per item
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t w_row_bytes = k >> 1;
  const int64_t s_row_bytes = k >> 4;

  int item = static_cast<int>(blockIdx.x);
  if (item >= items) return;
  const uint8_t* w_base = nullptr;
  const uint8_t* s_base = nullptr;
  const auto select = [&](int index) {
    const Chunk& chunk = s_chunks[index / tiles];
    const int64_t column = static_cast<int64_t>(index % tiles) * (MT * 16) + 2 * g;
    w_base = weight + static_cast<int64_t>(chunk.expert) * weight_expert_stride + column * w_row_bytes + t * 16;
    s_base = block_scales + static_cast<int64_t>(chunk.expert) * scale_expert_stride + column * s_row_bytes + t * 2;
  };
  uint4 next_even[MT], next_odd[MT];
  uint32_t next_scale_even[MT], next_scale_odd[MT];
  const auto load_weights = [&](int step) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint8_t* w = w_base + (m * 16) * w_row_bytes + step * 64;
      const uint8_t* s = s_base + (m * 16) * s_row_bytes + step * 8;
      next_even[m] = LoadWeightU4Streaming(w);
      next_odd[m] = LoadWeightU4Streaming(w + w_row_bytes);
      next_scale_even[m] = __ldg(reinterpret_cast<const uint16_t*>(s));
      next_scale_odd[m] = __ldg(reinterpret_cast<const uint16_t*>(s + s_row_bytes));
    }
  };
  select(item);
  load_weights(warp_id);
  if constexpr (!FusedSwiGlu) onnxruntime::cuda::GridWait();

  int buffer = 0;
#pragma unroll 1
  while (item < items) {
    const Chunk chunk = s_chunks[item / tiles];
    const int first_column = (item % tiles) * (MT * 16);
    const int next_item = item + static_cast<int>(gridDim.x);
    const int route = chunk.first_route + min(g, chunk.routes - 1);
    const __nv_bfloat16* act_row = act + static_cast<int64_t>(s_source_row[route]) * k;
    float acc[MT][4] = {};
#pragma unroll 1
    for (int step = warp_id; step < steps; step += 4) {
      const auto* x = reinterpret_cast<const uint4*>(act_row + step * 128 + t * 32);
      const uint4 b0 = x[0], b1 = x[1], b2 = x[2], b3 = x[3];
      uint4 even[MT], odd[MT];
      uint32_t scale_even[MT], scale_odd[MT];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        even[m] = next_even[m];
        odd[m] = next_odd[m];
        scale_even[m] = next_scale_even[m];
        scale_odd[m] = next_scale_odd[m];
      }
      int next_step = step + 4;
      if (next_step >= steps && next_item < items) {
        select(next_item);
        next_step = warp_id;
      }
      if (next_step < steps) load_weights(next_step);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t se = RoundedScalePair<__nv_bfloat16>(scale_even[m], chunk.global_scale);
        const uint32_t so = RoundedScalePair<__nv_bfloat16>(scale_odd[m], chunk.global_scale);
        const uint32_t se_lo = __byte_perm(se, se, 0x1010u), so_lo = __byte_perm(so, so, 0x1010u);
        const uint32_t se_hi = __byte_perm(se, se, 0x3232u), so_hi = __byte_perm(so, so, 0x3232u);
        AccumNvfp4WordPair(acc[m], even[m].x, odd[m].x, se_lo, so_lo, b0);
        AccumNvfp4WordPair(acc[m], even[m].y, odd[m].y, se_lo, so_lo, b1);
        AccumNvfp4WordPair(acc[m], even[m].z, odd[m].z, se_hi, so_hi, b2);
        AccumNvfp4WordPair(acc[m], even[m].w, odd[m].w, se_hi, so_hi, b3);
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      s_red[buffer][warp_id][m * 16 + 2 * g][2 * t] = acc[m][0];
      s_red[buffer][warp_id][m * 16 + 2 * g][2 * t + 1] = acc[m][1];
      s_red[buffer][warp_id][m * 16 + 2 * g + 1][2 * t] = acc[m][2];
      s_red[buffer][warp_id][m * 16 + 2 * g + 1][2 * t + 1] = acc[m][3];
    }
    // The next item writes the other buffer, so one barrier per item protects both.
    __syncthreads();
    const __nv_bfloat16* expert_bias = EnableBias ? (bias + static_cast<int64_t>(chunk.expert) * n) : nullptr;
    if (tid < MT * 64) {
      const int r = tid / (MT * 8);
      const int pair = tid - r * (MT * 8);
      if (r < chunk.routes) {
        const auto& red = s_red[buffer];
        const float even_sum = red[0][2 * pair][r] + red[1][2 * pair][r] + red[2][2 * pair][r] + red[3][2 * pair][r];
        const float odd_sum =
            red[0][2 * pair + 1][r] + red[1][2 * pair + 1][r] + red[2][2 * pair + 1][r] + red[3][2 * pair + 1][r];
        StoreMoeGemvFp4Pair<__nv_bfloat16, FusedSwiGlu, EnableBias>(even_sum, odd_sum, expert_bias, out,
                                                                    chunk.first_route + r, first_column + 2 * pair, n,
                                                                    chunk.expert, activation_params);
      }
    }
    buffer ^= 1;
    item = next_item;
  }
#endif
}

// Direct Tensor-Core NVFP4 prefill kernel (256 threads = 8 warps, 128 cols x up to 64 routes per CTA).
// Streams row-major NVFP4 weights straight from HBM into registers and reuses each decoded weight across 8 MMA
// route-subtiles (64 routes), completely eliminating the 2.04 GiB HBM BF16 dequantization pass and scratch buffer!
template <bool FusedSwiGlu, bool EnableBias>
__global__ void __launch_bounds__(256, 2) MoePrefillTcNvfp4RowMajorKernel(
    const __nv_bfloat16* act, const uint8_t* weight, const uint8_t* block_scales, const float* global_scales,
    const __nv_bfloat16* bias, __nv_bfloat16* out,
    const int64_t* expert_first_token_offset, int num_experts,
    int64_t weight_expert_stride, int64_t scale_expert_stride, int n, int k,
    cutlass_kernels::ActivationParams activation_params,
    const int* permuted_row_to_source_row, int num_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ uint4 s_x[64][36];
  __shared__ int s_tile_off[1025];
  __shared__ int s_src_rows[64];
  __shared__ int s_warp_sum[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (num_experts <= 256) {
    int my_tiles = 0;
    if (tid < num_experts) {
      const int64_t c = expert_first_token_offset[tid + 1] - expert_first_token_offset[tid];
      my_tiles = static_cast<int>((c + 63) >> 6);
    }
    int scan = my_tiles;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane >= off) scan += up;
    }
    if (lane == 31) s_warp_sum[warp_id] = scan;
    __syncthreads();
    if (warp_id == 0) {
      int ws = (lane < 8) ? s_warp_sum[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, ws, off);
        if (lane >= off) ws += up;
      }
      if (lane < 8) s_warp_sum[lane] = ws;
    }
    __syncthreads();
    const int base = (warp_id > 0) ? s_warp_sum[warp_id - 1] : 0;
    if (tid == 0) s_tile_off[0] = 0;
    if (tid < num_experts) s_tile_off[tid + 1] = base + scan;
  } else if (tid == 0) {
    int acc_t = 0;
    s_tile_off[0] = 0;
    int64_t prev = expert_first_token_offset[0];
    for (int e = 0; e < num_experts; ++e) {
      const int64_t nxt = expert_first_token_offset[e + 1];
      acc_t += static_cast<int>((nxt - prev + 63) >> 6);
      s_tile_off[e + 1] = acc_t;
      prev = nxt;
    }
  }
  __syncthreads();

  const int tile_id = static_cast<int>(blockIdx.y);
  if (tile_id >= s_tile_off[num_experts]) {
    return;
  }

  // Binary search expert owning `tile_id`
  int lo = 0;
  int hi = num_experts - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_tile_off[mid] <= tile_id) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int expert = lo;
  const int local_tile = tile_id - s_tile_off[expert];
  const int row0 = static_cast<int>(expert_first_token_offset[expert]) + local_tile * 64;
  const int rem_routes = static_cast<int>(expert_first_token_offset[expert + 1]) - row0;
  const int routes = rem_routes < 64 ? rem_routes : 64;
  const int num_subtiles = (routes + 7) >> 3;
  const int padded_routes = num_subtiles * 8;

  if (tid < 64) {
    const int rc = tid < routes ? tid : (routes - 1);
    const int r_idx = row0 + rc;
    s_src_rows[tid] = permuted_row_to_source_row ? (permuted_row_to_source_row[r_idx] % num_rows) : r_idx;
  }
  __syncthreads();

  const int g = lane >> 2;
  const int t = lane & 3;
  const int col_e = static_cast<int>(blockIdx.x) * 128 + warp_id * 16 + 2 * g;
  const int col_o = col_e + 1;
  const int64_t w_row_bytes = k >> 1;
  const int64_t s_row_bytes = k >> 4;
  const uint8_t* we_base = weight + static_cast<int64_t>(expert) * weight_expert_stride + col_e * w_row_bytes;
  const uint8_t* wo_base = weight + static_cast<int64_t>(expert) * weight_expert_stride + col_o * w_row_bytes;
  const uint8_t* se_base = block_scales + static_cast<int64_t>(expert) * scale_expert_stride + col_e * s_row_bytes;
  const uint8_t* so_base = block_scales + static_cast<int64_t>(expert) * scale_expert_stride + col_o * s_row_bytes;
  const float global_scale = global_scales[expert];

  float acc[8][4];
#pragma unroll
  for (int st = 0; st < 8; ++st) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[st][i] = 0.0f;
    }
  }

  for (int k_base = 0; k_base < k; k_base += 256) {
    const int chunk_k = (k - k_base) < 256 ? (k - k_base) : 256;
    const int chunk_u4 = chunk_k >> 3;
    const int total_u4 = padded_routes * chunk_u4;
    if (chunk_u4 == 32) {
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int r = idx >> 5;
        const int u = idx & 31;
        s_x[r][u] = (r < routes)
                        ? *reinterpret_cast<const uint4*>(act + static_cast<int64_t>(s_src_rows[r]) * k + k_base + (u << 3))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int r = idx / chunk_u4;
        const int u = idx - r * chunk_u4;
        s_x[r][u] = (r < routes)
                        ? *reinterpret_cast<const uint4*>(act + static_cast<int64_t>(s_src_rows[r]) * k + k_base + (u << 3))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int k64_start = k_base >> 6;
    const int k64_cnt = chunk_k >> 6;
    uint2 cur_we = LoadWeightU2Streaming(we_base + k64_start * 32 + t * 8);
    uint2 cur_wo = LoadWeightU2Streaming(wo_base + k64_start * 32 + t * 8);
    uint32_t cur_se = __ldg(se_base + k64_start * 4 + t);
    uint32_t cur_so = __ldg(so_base + k64_start * 4 + t);
#pragma unroll 1
    for (int lk = 0; lk < k64_cnt; ++lk) {
      uint2 nxt_we = make_uint2(0u, 0u);
      uint2 nxt_wo = make_uint2(0u, 0u);
      uint32_t nxt_se = 0u;
      uint32_t nxt_so = 0u;
      if (lk + 1 < k64_cnt) {
        const int nk64 = k64_start + lk + 1;
        nxt_we = LoadWeightU2Streaming(we_base + nk64 * 32 + t * 8);
        nxt_wo = LoadWeightU2Streaming(wo_base + nk64 * 32 + t * 8);
        nxt_se = __ldg(se_base + nk64 * 4 + t);
        nxt_so = __ldg(so_base + nk64 * 4 + t);
      }
      const uint32_t sc_pair = RoundedScalePair<__nv_bfloat16>(cur_se | (cur_so << 8), global_scale);
      const uint32_t se_splat = __byte_perm(sc_pair, sc_pair, 0x1010u);
      const uint32_t so_splat = __byte_perm(sc_pair, sc_pair, 0x3232u);

      const uint32_t e0_bf = DecodeNvfp4ByteBf16x2(cur_we.x & 0xFFu, se_splat);
      const uint32_t o0_bf = DecodeNvfp4ByteBf16x2(cur_wo.x & 0xFFu, so_splat);
      const uint32_t e1_bf = DecodeNvfp4ByteBf16x2((cur_we.x >> 8) & 0xFFu, se_splat);
      const uint32_t o1_bf = DecodeNvfp4ByteBf16x2((cur_wo.x >> 8) & 0xFFu, so_splat);
      const uint32_t e2_bf = DecodeNvfp4ByteBf16x2((cur_we.x >> 16) & 0xFFu, se_splat);
      const uint32_t o2_bf = DecodeNvfp4ByteBf16x2((cur_wo.x >> 16) & 0xFFu, so_splat);
      const uint32_t e3_bf = DecodeNvfp4ByteBf16x2((cur_we.x >> 24) & 0xFFu, se_splat);
      const uint32_t o3_bf = DecodeNvfp4ByteBf16x2((cur_wo.x >> 24) & 0xFFu, so_splat);

      const uint32_t e4_bf = DecodeNvfp4ByteBf16x2(cur_we.y & 0xFFu, se_splat);
      const uint32_t o4_bf = DecodeNvfp4ByteBf16x2(cur_wo.y & 0xFFu, so_splat);
      const uint32_t e5_bf = DecodeNvfp4ByteBf16x2((cur_we.y >> 8) & 0xFFu, se_splat);
      const uint32_t o5_bf = DecodeNvfp4ByteBf16x2((cur_wo.y >> 8) & 0xFFu, so_splat);
      const uint32_t e6_bf = DecodeNvfp4ByteBf16x2((cur_we.y >> 16) & 0xFFu, se_splat);
      const uint32_t o6_bf = DecodeNvfp4ByteBf16x2((cur_wo.y >> 16) & 0xFFu, so_splat);
      const uint32_t e7_bf = DecodeNvfp4ByteBf16x2((cur_we.y >> 24) & 0xFFu, se_splat);
      const uint32_t o7_bf = DecodeNvfp4ByteBf16x2((cur_wo.y >> 24) & 0xFFu, so_splat);

#pragma unroll
      for (int st = 0; st < 8; ++st) {
        if (st < num_subtiles) {
          const uint4 b_vec0 = s_x[st * 8 + g][lk * 8 + 2 * t];
          const uint4 b_vec1 = s_x[st * 8 + g][lk * 8 + 2 * t + 1];
          MmaNvfp4Bf16(acc[st], e0_bf, o0_bf, e1_bf, o1_bf, b_vec0.x, b_vec0.y);
          MmaNvfp4Bf16(acc[st], e2_bf, o2_bf, e3_bf, o3_bf, b_vec0.z, b_vec0.w);
          MmaNvfp4Bf16(acc[st], e4_bf, o4_bf, e5_bf, o5_bf, b_vec1.x, b_vec1.y);
          MmaNvfp4Bf16(acc[st], e6_bf, o6_bf, e7_bf, o7_bf, b_vec1.z, b_vec1.w);
        }
      }
      cur_we = nxt_we;
      cur_wo = nxt_wo;
      cur_se = nxt_se;
      cur_so = nxt_so;
    }
    __syncthreads();
  }

  const __nv_bfloat16* expert_bias = EnableBias ? (bias + static_cast<int64_t>(expert) * n) : nullptr;
#pragma unroll
  for (int st = 0; st < 8; ++st) {
    if (st < num_subtiles) {
      const int r_base = st * 8;
      if (r_base + 2 * t < routes) {
        StoreMoeGemvFp4Pair<__nv_bfloat16, FusedSwiGlu, EnableBias>(
            acc[st][0], acc[st][2], expert_bias, out, row0 + r_base + 2 * t, col_e, n, expert, activation_params);
      }
      if (r_base + 2 * t + 1 < routes) {
        StoreMoeGemvFp4Pair<__nv_bfloat16, FusedSwiGlu, EnableBias>(
            acc[st][1], acc[st][3], expert_bias, out, row0 + r_base + 2 * t + 1, col_e, n, expert, activation_params);
      }
    }
  }
#endif
}

// A CTA covers Warps * 32 / (KLanes / 2) * 2 adjacent columns of one expanded row. Each thread loads
// `Batch` K tiles (KLanes blocks of 16 elements per column) at a time and prefetches the next batch while
// it accumulates the current one.
template <typename T, bool FusedSwiGlu, bool EnableBias, int KLanes, int Warps, int Batch, int MinBlocks>
__global__ void __launch_bounds__(Warps * 32, MinBlocks) MoeGemvFp4DecodeKernel(
    const T* act, const uint8_t* weight, const uint8_t* block_scales, const float* global_scales,
    const T* bias, T* out,
    const int64_t* expert_first_token_offset, const int* permuted_row_to_expert, int num_experts,
    int64_t weight_expert_stride, int64_t scale_expert_stride, int n, int k,
    cutlass_kernels::ActivationParams activation_params,
    const int* permuted_row_to_source_row, int num_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int kThreadsPerColumn = KLanes / 2;
  constexpr int kThreads = Warps * 32;
  constexpr int kColsPerCta = kThreads / kThreadsPerColumn * kDecodeColsPerThread;
  constexpr int kTileBytes = KLanes * 8;  // weight bytes of one column and tile
  constexpr unsigned kFullMask = 0xffffffffu;
  static_assert(KLanes == 4 || KLanes == 8);
  static_assert(Batch >= 1);

  // Programmatic dependent launch (only active when launched with the PDL attribute, otherwise no-ops): let the next
  // kernel of the MoE chain start its prologue while this one runs. FC2 reads only data of kernels that completed
  // before FC1 passed its wait (expert maps, weights) before its own wait and the FC1 output after it.
  // FC1 triggers only after its own wait (the routing kernel may be its primary grid), so FC2 and the finalize
  // kernel, which read routing metadata before their waits, never launch before that metadata is complete.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (FusedSwiGlu) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  asm volatile("griddepcontrol.launch_dependents;");
#endif

  const int row = static_cast<int>(blockIdx.x);
  int expert = permuted_row_to_expert != nullptr ? permuted_row_to_expert[row] : 0;
#pragma unroll 1
  for (int expert_index = 0; expert_index < num_experts && permuted_row_to_expert == nullptr; ++expert_index) {
    if (row >= static_cast<int>(expert_first_token_offset[expert_index + 1])) {
      expert = expert_index + 1;
      continue;
    }
    break;
  }
  if (expert < 0 || expert >= num_experts) {
    return;
  }

  const int j = threadIdx.x % kThreadsPerColumn;
  const int first_column = static_cast<int>(blockIdx.y) * kColsPerCta +
                           (static_cast<int>(threadIdx.x) / kThreadsPerColumn) * kDecodeColsPerThread;
  const bool column_valid = first_column < n;  // n is even, so both columns of a thread are valid or neither
  const int source_row = permuted_row_to_source_row ? permuted_row_to_source_row[row] % num_rows : row;
  const int blocks = k / 16;
  const int tiles = (blocks + KLanes - 1) / KLanes;

  const uint8_t* weight_row = weight + static_cast<int64_t>(expert) * weight_expert_stride +
                              static_cast<int64_t>(first_column) * (k / 2) + j * 16;
  const uint8_t* scale_row = block_scales + static_cast<int64_t>(expert) * scale_expert_stride +
                             static_cast<int64_t>(first_column) * blocks + j * 2;

  // Threads whose lane pair lies past the end of K in a tile load nothing and skip the tile.
  const auto tile_valid = [&](int tile) { return column_valid && tile * KLanes + j * 2 < blocks; };
  const auto load_batch = [&](int first_tile, uint4(&packed)[Batch][kDecodeColsPerThread],
                              uint32_t (&scale_codes)[Batch][kDecodeColsPerThread]) {
#pragma unroll
    for (int b = 0; b < Batch; ++b) {
      const int tile = first_tile + b;
      const bool valid = tile < tiles && tile_valid(tile);
#pragma unroll
      for (int c = 0; c < kDecodeColsPerThread; ++c) {
        packed[b][c] = valid ? LoadWeightStreaming(weight_row + static_cast<int64_t>(c) * (k / 2) + tile * kTileBytes)
                             : make_uint4(0, 0, 0, 0);
        scale_codes[b][c] =
            valid ? *reinterpret_cast<const uint16_t*>(scale_row + static_cast<int64_t>(c) * blocks + tile * KLanes)
                  : 0u;
      }
    }
  };

  uint4 packed[Batch][kDecodeColsPerThread];
  uint32_t scale_codes[Batch][kDecodeColsPerThread];
  load_batch(0, packed, scale_codes);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (!FusedSwiGlu) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // the activation row is the FC1 output
  }
#endif
  // Stage the activation row as FP32, one padded 32-element unit per lane pair.
  extern __shared__ __align__(16) float act_smem[];
  {
    const uint4* source = reinterpret_cast<const uint4*>(act + static_cast<int64_t>(source_row) * k);
    for (int index = threadIdx.x; index < k / 8; index += kThreads) {
      const uint4 raw = source[index];
      const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
      float values[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        values[2 * i] = PackedLowToFloat<T>(words[i]);
        values[2 * i + 1] = PackedHighToFloat<T>(words[i]);
      }
      float* destination = act_smem + (index / 4) * kDecodeActUnitStride + (index % 4) * 8;
      *reinterpret_cast<float4*>(destination) = make_float4(values[0], values[1], values[2], values[3]);
      *reinterpret_cast<float4*>(destination + 4) = make_float4(values[4], values[5], values[6], values[7]);
    }
  }
  const float global_scale = global_scales[expert];
  const bool fast_scales = fabsf(global_scale) * 448.0f < 3.98f;
  __syncthreads();

  float chain[kDecodeColsPerThread][4] = {};
#pragma unroll 1
  for (int first_tile = 0; first_tile < tiles; first_tile += Batch) {
    uint4 current_packed[Batch][kDecodeColsPerThread];
    uint32_t current_codes[Batch][kDecodeColsPerThread];
#pragma unroll
    for (int b = 0; b < Batch; ++b) {
#pragma unroll
      for (int c = 0; c < kDecodeColsPerThread; ++c) {
        current_packed[b][c] = packed[b][c];
        current_codes[b][c] = scale_codes[b][c];
      }
    }
    if (first_tile + Batch < tiles) {
      load_batch(first_tile + Batch, packed, scale_codes);
    }
#pragma unroll
    for (int b = 0; b < Batch; ++b) {
      const int tile = first_tile + b;
      if (tile < tiles && tile_valid(tile)) {
        const float* unit_act = act_smem + (tile * (KLanes / 2) + j) * kDecodeActUnitStride;
        AccumulateWeightVector<T>(current_packed[b], current_codes[b], global_scale, fast_scales, unit_act, chain);
      }
    }
  }

  // Lane totals (acc_even + acc_odd) of the two lanes of the pair, then the xor tree over lane distances
  // KLanes / 2 .. 2 as shuffles between the threads of a column.
  float lane_total[kDecodeColsPerThread][2];
#pragma unroll
  for (int c = 0; c < kDecodeColsPerThread; ++c) {
    lane_total[c][0] = chain[c][0] + chain[c][1];
    lane_total[c][1] = chain[c][2] + chain[c][3];
#pragma unroll
    for (int offset = kThreadsPerColumn / 2; offset > 0; offset /= 2) {
      lane_total[c][0] += __shfl_xor_sync(kFullMask, lane_total[c][0], offset);
      lane_total[c][1] += __shfl_xor_sync(kFullMask, lane_total[c][1], offset);
    }
  }
  if (j == 0 && column_valid) {
    const T* expert_bias = EnableBias ? bias + static_cast<int64_t>(expert) * n : nullptr;
    StoreMoeGemvFp4Pair<T, FusedSwiGlu, EnableBias>(
        lane_total[0][0] + lane_total[0][1], lane_total[1][0] + lane_total[1][1], expert_bias, out, row,
        first_column, n, expert, activation_params);
  }
#endif
}

// Opt-out for the programmatic dependent launch of FC2 (env ORT_FP4_GEMV_PDL=0).
static bool Fp4MoeGemvUsePdl() {
  static const bool enabled = onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_FP4_GEMV_PDL", 1) != 0;
  return enabled;
}

template <typename KernelPtr>
static bool QuerySm90DecodeKernelCaps(KernelPtr kernel, bool* pdl_supported = nullptr) {
  if (pdl_supported != nullptr) {
    *pdl_supported = false;
  }
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  int sm_major = 0;
  int sm_minor = 0;
  if (cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int dev_sm = sm_major * 10 + sm_minor;
  if (dev_sm < 89) {
    return false;
  }
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const bool image_available = attributes.ptxVersion >= 89 && attributes.binaryVersion >= 89;
  if (!image_available) {
    return false;
  }
  if (pdl_supported != nullptr) {
    int driver_version = 0;
    if (dev_sm >= 90 && cudaDriverGetVersion(&driver_version) == cudaSuccess) {
      *pdl_supported = driver_version >= 12000;
    } else {
      (void)cudaGetLastError();
    }
  }
  return true;
}

template <typename T, bool FusedSwiGlu>
void LaunchMoeGemvFp4RawNPacked(
    const T* act, const uint8_t* weight, const uint8_t* block_scales, const float* global_scales,
    const T* bias, T* out,
    const int64_t* expert_first_token_offset, const int* permuted_row_to_expert, int num_experts,
    int64_t expanded_num_rows, int64_t n, int64_t k, cutlass_kernels::ActivationParams activation_params,
    const int* permuted_row_to_source_row, int64_t num_rows, cudaStream_t stream, bool weights_row_major, int sm,
    bool decode_scale_eligible = false, bool* decode_kernel_launched = nullptr,
    bool programmatic_dependent_launch = false, int group_size = 16) {
  if (decode_kernel_launched != nullptr) {
    *decode_kernel_launched = false;
  }
  constexpr int kThreads = 128;
  constexpr int kColsPerBlock = 16;
  const int64_t weight_expert_stride = n * k / 2;
  const int64_t scale_expert_stride = n * (k / group_size);
  const dim3 grid(static_cast<unsigned>(expanded_num_rows), static_cast<unsigned>((n + kColsPerBlock - 1) / kColsPerBlock));
  if (weights_row_major) {
    static const int enable_nvfp4_tc =
        onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_ENABLE_NVFP4_TC_GEMV", 1);
    static const int nvfp4_tc_min_rows =
        onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_NVFP4_TC_MIN_ROWS", 16);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const int64_t max_tiles_64 = (expanded_num_rows / 64) + num_experts;
      static const bool use_persistent =
          onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_NVFP4_TC_PERSISTENT", 1) != 0;
      static const int persistent_max_routes = std::min(
          kMultiRequestRoutes,
          onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_NVFP4_TC_PERSISTENT_MAX_ROUTES", kMultiRequestRoutes));
      const bool persistent_shape = use_persistent && k % 512 == 0 && k <= kDecodeMaxK && n % 32 == 0;
      // A request has at most 8 rows. With more than 8 experts per row their routes exceed kDecodeRoutes, and the kernel stays.
      const int64_t max_tc_routes = persistent_shape && num_rows > 8 ? std::max(kDecodeRoutes, persistent_max_routes) : kDecodeRoutes;
      if (enable_nvfp4_tc != 0 && group_size == 16 && sm >= 89 && expanded_num_rows > max_tc_routes &&
          expanded_num_rows <= std::numeric_limits<int>::max() &&
          num_rows > 0 && num_rows <= std::numeric_limits<int>::max() &&
          max_tiles_64 > 0 && max_tiles_64 <= 65535 &&
          k > 0 && k <= std::numeric_limits<int>::max() && k % 128 == 0 &&
          n > 0 && n <= std::numeric_limits<int>::max() && n % 128 == 0 &&
          num_experts > 0 && num_experts <= 1024 && expert_first_token_offset != nullptr &&
          reinterpret_cast<uintptr_t>(weight) % 8 == 0 && reinterpret_cast<uintptr_t>(act) % 16 == 0) {
        static thread_local int cached_pf_sm = -1;
        static thread_local bool pf_available = false;
        if (cached_pf_sm != sm) {
          pf_available = QuerySm90DecodeKernelCaps(MoePrefillTcNvfp4RowMajorKernel<FusedSwiGlu, false>) &&
                         QuerySm90DecodeKernelCaps(MoePrefillTcNvfp4RowMajorKernel<FusedSwiGlu, true>);
          cached_pf_sm = sm;
        }
        if (pf_available) {
          const dim3 pf_grid(static_cast<unsigned>(n / 128), static_cast<unsigned>(max_tiles_64));
          if (bias != nullptr) {
            MoePrefillTcNvfp4RowMajorKernel<FusedSwiGlu, true><<<pf_grid, 256, 0, stream>>>(
                act, weight, block_scales, global_scales, bias, out,
                expert_first_token_offset, num_experts,
                weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k),
                activation_params, permuted_row_to_source_row, static_cast<int>(num_rows));
          } else {
            MoePrefillTcNvfp4RowMajorKernel<FusedSwiGlu, false><<<pf_grid, 256, 0, stream>>>(
                act, weight, block_scales, global_scales, bias, out,
                expert_first_token_offset, num_experts,
                weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k),
                activation_params, permuted_row_to_source_row, static_cast<int>(num_rows));
          }
          CUDA_CALL_THROW(cudaGetLastError());
          if (decode_kernel_launched != nullptr) {
            *decode_kernel_launched = true;
          }
          return;
        }
      }

      if (enable_nvfp4_tc != 0 && group_size == 16 && sm >= 89 && expanded_num_rows >= nvfp4_tc_min_rows &&
          expanded_num_rows <= max_tc_routes && num_rows > 0 && num_rows <= std::numeric_limits<int>::max() &&
          k > 0 && k % 128 == 0 && k <= kDecodeMaxK &&
          n > 0 && n <= std::numeric_limits<int>::max() && n % 16 == 0 &&
          expert_first_token_offset != nullptr && permuted_row_to_expert != nullptr &&
          reinterpret_cast<uintptr_t>(weight) % 16 == 0 && reinterpret_cast<uintptr_t>(block_scales) % 2 == 0 &&
          reinterpret_cast<uintptr_t>(act) % 16 == 0) {
        static thread_local int cached_tc_sm = -1;
        static thread_local bool tc_available = false;
        if (cached_tc_sm != sm) {
          tc_available = QuerySm90DecodeKernelCaps(MoeGemvTcNvfp4RowMajorKernel<FusedSwiGlu, false, 1>) &&
                         QuerySm90DecodeKernelCaps(MoeGemvTcNvfp4RowMajorKernel<FusedSwiGlu, true, 1>);
          cached_tc_sm = sm;
        }
        if (tc_available) {
          static const int tc_mt_env =
              onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_NVFP4_TC_MT", 0);
          // Default to MT=2 on small-K (K <= 512, e.g. Qwen4 FC2 N=2048 K=512) to halve CTA count and leader
          // discovery overhead; ORT_NVFP4_TC_MT=1 or 2 overrides for A/B benchmarking.
          const bool use_mt2 = (n % 32 == 0) &&
                               (tc_mt_env == 2 || (tc_mt_env == 0 && k <= 512 && n >= 1024));
          const unsigned max_chunks = static_cast<unsigned>(expanded_num_rows);
          static onnxruntime::cuda::CudaPerDeviceFlag sm90_image;
          const bool use_pdl = programmatic_dependent_launch && Fp4MoeGemvUsePdl() && sm90_image.Get([](int device) {
            return onnxruntime::cuda::DeviceRunsSm90Kernels(device,
                                                            MoeGemvTcNvfp4RowMajorKernel<FusedSwiGlu, false, 1>);
          });
          const auto launch_tc = [&](auto kernel, dim3 grid, auto... args) {
            CUDA_CALL_THROW(onnxruntime::cuda::LaunchKernel(kernel, grid, dim3(128), stream, use_pdl, args...));
          };
          if (persistent_shape) {
            // Two blocks per SM keep the memory system busy; more of them end less evenly.
            const unsigned one_wave = 2u * static_cast<unsigned>(onnxruntime::llm::common::getMultiProcessorCount());
            const auto launch_persistent = [&](auto kernel) {
              launch_tc(kernel, dim3(std::min(one_wave, static_cast<unsigned>(n / 32) * max_chunks)), act, weight,
                        block_scales, global_scales, bias, out, expert_first_token_offset, permuted_row_to_expert,
                        num_experts, weight_expert_stride, scale_expert_stride, static_cast<int>(n),
                        static_cast<int>(k), activation_params, permuted_row_to_source_row, static_cast<int>(num_rows),
                        static_cast<int>(expanded_num_rows));
            };
            const auto launch_for_bias = [&](auto max_routes) {
              if (bias != nullptr) {
                launch_persistent(MoeGemvTcNvfp4PersistentKernel<FusedSwiGlu, true, decltype(max_routes)::value>);
              } else {
                launch_persistent(MoeGemvTcNvfp4PersistentKernel<FusedSwiGlu, false, decltype(max_routes)::value>);
              }
            };
            if (expanded_num_rows > kDecodeRoutes) {
              launch_for_bias(std::integral_constant<int, kMultiRequestRoutes>{});
            } else {
              launch_for_bias(std::integral_constant<int, kDecodeRoutes>{});
            }
          } else if (use_mt2) {
            const dim3 tc_grid(static_cast<unsigned>(n / 32), max_chunks);
            if (bias != nullptr) {
              launch_tc(MoeGemvTcNvfp4RowMajorKernel<FusedSwiGlu, true, 2>, tc_grid,
                        act, weight, block_scales, global_scales, bias, out,
                        expert_first_token_offset, permuted_row_to_expert, num_experts,
                        weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k),
                        activation_params, permuted_row_to_source_row, static_cast<int>(num_rows),
                        static_cast<int>(expanded_num_rows));
            } else {
              launch_tc(MoeGemvTcNvfp4RowMajorKernel<FusedSwiGlu, false, 2>, tc_grid,
                        act, weight, block_scales, global_scales, bias, out,
                        expert_first_token_offset, permuted_row_to_expert, num_experts,
                        weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k),
                        activation_params, permuted_row_to_source_row, static_cast<int>(num_rows),
                        static_cast<int>(expanded_num_rows));
            }
          } else {
            const dim3 tc_grid(static_cast<unsigned>(n / 16), max_chunks);
            if (bias != nullptr) {
              launch_tc(MoeGemvTcNvfp4RowMajorKernel<FusedSwiGlu, true, 1>, tc_grid,
                        act, weight, block_scales, global_scales, bias, out,
                        expert_first_token_offset, permuted_row_to_expert, num_experts,
                        weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k),
                        activation_params, permuted_row_to_source_row, static_cast<int>(num_rows),
                        static_cast<int>(expanded_num_rows));
            } else {
              launch_tc(MoeGemvTcNvfp4RowMajorKernel<FusedSwiGlu, false, 1>, tc_grid,
                        act, weight, block_scales, global_scales, bias, out,
                        expert_first_token_offset, permuted_row_to_expert, num_experts,
                        weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k),
                        activation_params, permuted_row_to_source_row, static_cast<int>(num_rows),
                        static_cast<int>(expanded_num_rows));
            }
          }
          CUDA_CALL_THROW(cudaGetLastError());
          if (decode_kernel_launched != nullptr) {
            *decode_kernel_launched = true;
          }
          return;
        }
      }
    }

    static const bool enable_expert_reuse =
        onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_NVFP4_FC1_EXPERT_REUSE", 0) == 1;
    // Decode kernel mode (env ORT_FP4_GEMV_DECODE_KERNEL):
    //   0: disabled (always use MoeGemvFp4RawKPackedKernel)
    //   1: default (measured SM89/SM90 envelope with verified table-free scale eligibility)
    //   2: opt-in full kernel envelope (SM89+, up to 80 expanded rows, K <= 8192, including generic scale fallback)
    static const int decode_mode =
        onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_FP4_GEMV_DECODE_KERNEL", 1);
    const bool reuse_experts = enable_expert_reuse && FusedSwiGlu && n == 1280 && k == 2560 &&
                               expanded_num_rows >= 40 && expert_first_token_offset != nullptr &&
                               permuted_row_to_expert != nullptr;
    static const bool native_scale =
        onnxruntime::ParseEnvironmentVariableWithDefault<bool>("ORT_NVFP4_GEMV_NATIVE_SCALE", false);
    static const bool native_scale_supported = native_scale && Fp4MoeGemvSupportsNativeScale();
    const bool allow_extended_decode_envelope = decode_mode >= 2;
    const bool prefer_native_kpacked_fp16 =
        std::is_same_v<T, half> && native_scale_supported && k <= 1024;
    const bool decode_envelope_ok =
        group_size == 16 &&
        (allow_extended_decode_envelope
             ? (sm >= 89)
             : ((sm == 89 || sm == 90) && decode_scale_eligible && !prefer_native_kpacked_fp16 &&
                expanded_num_rows <= kDecodeDefaultMaxExpandedRows &&
                n <= kDecodeDefaultMaxN && k <= kDecodeDefaultMaxK));
    // Decode kernel: same summation order and KLanes dispatch as the KPacked kernel below (bit-identical).
    // It steps aside for the expert-reuse variant and for shapes/alignments/scales outside the active envelope.
    if (!reuse_experts && decode_mode != 0 && decode_envelope_ok && expanded_num_rows <= kDecodeMaxExpandedRows &&
        k % 32 == 0 && k <= kDecodeMaxK && n % 2 == 0 && reinterpret_cast<uintptr_t>(weight) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(block_scales) % 2 == 0 && reinterpret_cast<uintptr_t>(act) % 16 == 0) {
      const size_t decode_smem = static_cast<size_t>(k / 32) * kDecodeActUnitStride * sizeof(float);
      const auto launch_decode = [&](auto k_lanes, auto warps_tag, auto batch_tag, auto min_blocks_tag) {
        constexpr int kKLanes = decltype(k_lanes)::value;
        constexpr int kWarps = decltype(warps_tag)::value;
        constexpr int kBatch = decltype(batch_tag)::value;
        constexpr int kMinBlocks = decltype(min_blocks_tag)::value;
        constexpr int kBlockCols = kWarps * 32 / (kKLanes / 2) * kDecodeColsPerThread;
        const dim3 decode_grid(static_cast<unsigned>(expanded_num_rows),
                               static_cast<unsigned>((n + kBlockCols - 1) / kBlockCols));
        const auto launch_bias = [&](auto bias_tag) {
          constexpr bool kEnableBias = decltype(bias_tag)::value;
          auto kernel = MoeGemvFp4DecodeKernel<T, FusedSwiGlu, kEnableBias, kKLanes, kWarps, kBatch, kMinBlocks>;
          // PTX compiled below SM90 has an empty decode body, even when JIT-loaded on SM90+.
          // Image selection depends on the device SM; refresh when a thread switches architectures.
          static thread_local int cached_sm = -1;
          static thread_local bool available = false;
          static thread_local bool pdl_supported = false;
          if (cached_sm != sm) {
            available = QuerySm90DecodeKernelCaps(kernel, &pdl_supported);
            cached_sm = sm;
          }
          if (!available) {
            return false;
          }
          if (programmatic_dependent_launch && Fp4MoeGemvUsePdl() && pdl_supported) {
            cudaLaunchConfig_t config{};
            config.gridDim = decode_grid;
            config.blockDim = dim3(kWarps * 32);
            config.dynamicSmemBytes = decode_smem;
            config.stream = stream;
            cudaLaunchAttribute attribute[1]{};
            attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attribute[0].val.programmaticStreamSerializationAllowed = 1;
            config.attrs = attribute;
            config.numAttrs = 1;
            const cudaError_t status = cudaLaunchKernelEx(
                &config, kernel, act, weight, block_scales, global_scales, bias, out, expert_first_token_offset,
                permuted_row_to_expert, num_experts, weight_expert_stride, scale_expert_stride, static_cast<int>(n),
                static_cast<int>(k), activation_params, permuted_row_to_source_row, static_cast<int>(num_rows));
            if (status == cudaSuccess) {
              return true;
            }
            if (status != cudaErrorInvalidValue && status != cudaErrorNotSupported) {
              ORT_ENFORCE(status == cudaSuccess, "FP4 GEMV decode launch failed: ", cudaGetErrorString(status));
            }
            (void)cudaGetLastError();
            pdl_supported = false;
          }
          kernel<<<decode_grid, kWarps * 32, decode_smem, stream>>>(
              act, weight, block_scales, global_scales, bias, out,
              expert_first_token_offset, permuted_row_to_expert, num_experts,
              weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k),
              activation_params, permuted_row_to_source_row, static_cast<int>(num_rows));
          CUDA_CALL_THROW(cudaGetLastError());
          return true;
        };
        if (bias != nullptr) {
          return launch_bias(std::true_type{});
        } else {
          return launch_bias(std::false_type{});
        }
      };
      bool launched;
      if (k <= 1024) {
        launched = launch_decode(std::integral_constant<int, 4>{}, std::integral_constant<int, kDecodeK4Warps>{},
                                 std::integral_constant<int, kDecodeK4Batch>{}, std::integral_constant<int, kDecodeK4MinBlocks>{});
      } else {
        launched = launch_decode(std::integral_constant<int, 8>{}, std::integral_constant<int, kDecodeK8Warps>{},
                                 std::integral_constant<int, kDecodeK8Batch>{}, std::integral_constant<int, kDecodeK8MinBlocks>{});
      }
      if (launched) {
        if (decode_kernel_launched != nullptr) {
          *decode_kernel_launched = true;
        }
        return;
      }
    }
    const auto launch_k_packed = [&](auto k_lanes, auto reuse_rows, auto native_tag, auto mxfp4_tag) {
      constexpr int kKLanes = decltype(k_lanes)::value;
      constexpr bool kReuseRows = decltype(reuse_rows)::value;
      constexpr bool kNativeScale = decltype(native_tag)::value;
      constexpr bool kIsMxfp4 = decltype(mxfp4_tag)::value;
      constexpr int kNativeColsPerBlock = kThreads / kKLanes;
      const dim3 native_grid(static_cast<unsigned>(expanded_num_rows),
                             static_cast<unsigned>((n + kNativeColsPerBlock - 1) / kNativeColsPerBlock));
      if (bias != nullptr) {
        MoeGemvFp4RawKPackedKernel<T, FusedSwiGlu, true, kKLanes, kReuseRows, kNativeScale, kIsMxfp4><<<native_grid, kThreads, 0, stream>>>(
            act, weight, block_scales, global_scales, bias, out,
            expert_first_token_offset, permuted_row_to_expert, num_experts,
            weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k), activation_params,
            permuted_row_to_source_row, static_cast<int>(num_rows));
      } else {
        MoeGemvFp4RawKPackedKernel<T, FusedSwiGlu, false, kKLanes, kReuseRows, kNativeScale, kIsMxfp4><<<native_grid, kThreads, 0, stream>>>(
            act, weight, block_scales, global_scales, bias, out,
            expert_first_token_offset, permuted_row_to_expert, num_experts,
            weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k), activation_params,
            permuted_row_to_source_row, static_cast<int>(num_rows));
      }
    };
    const auto launch = [&](auto native_tag, auto mxfp4_tag) {
      if (k <= 1024) {
        launch_k_packed(std::integral_constant<int, 4>{}, std::false_type{}, native_tag, mxfp4_tag);
      } else if (reuse_experts) {
        launch_k_packed(std::integral_constant<int, 8>{}, std::true_type{}, native_tag, mxfp4_tag);
      } else {
        launch_k_packed(std::integral_constant<int, 8>{}, std::false_type{}, native_tag, mxfp4_tag);
      }
    };
    if (group_size == 32) {
      launch(std::false_type{}, std::true_type{});
    } else if (native_scale) {
      launch(std::true_type{}, std::false_type{});
    } else {
      launch(std::false_type{}, std::false_type{});
    }
    return;
  }
  const auto launch_n_packed = [&](auto mxfp4_tag) {
    constexpr bool kIsMxfp4 = decltype(mxfp4_tag)::value;
    if (bias != nullptr) {
      MoeGemvFp4RawNPackedKernel<T, FusedSwiGlu, true, kIsMxfp4><<<grid, kThreads, 0, stream>>>(
          act, weight, block_scales, global_scales, bias, out,
          expert_first_token_offset, permuted_row_to_expert, num_experts,
          weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k), activation_params,
          permuted_row_to_source_row, static_cast<int>(num_rows));
    } else {
      MoeGemvFp4RawNPackedKernel<T, FusedSwiGlu, false, kIsMxfp4><<<grid, kThreads, 0, stream>>>(
          act, weight, block_scales, global_scales, bias, out,
          expert_first_token_offset, permuted_row_to_expert, num_experts,
          weight_expert_stride, scale_expert_stride, static_cast<int>(n), static_cast<int>(k), activation_params,
          permuted_row_to_source_row, static_cast<int>(num_rows));
    }
  };
  if (group_size == 32) {
    launch_n_packed(std::true_type{});
  } else {
    launch_n_packed(std::false_type{});
  }
}

// MXFP4 GEMV shape support. Mirrors is_moe_gemv_supported but for the non-interleaved
// ColumnMajor layout: kInterleave = 1, so n need only be divisible by the CtaN tile width
// selected by `config`, and the per-thread step is StepK = 128 / activation_bits = 8
// (not 128 / weight_bits).
bool is_moe_gemv_fp4_supported(int sm, int64_t expanded_num_rows, int64_t n, int64_t k, int group_size,
                               MoeGemvConfig config, bool sm80_pair_interleaved, bool raw_n_packed,
                               bool weights_row_major) {
  if (sm < 80) {
    return false;
  }
  if (group_size != 16 && group_size != 32) {  // 32 = MXFP4 block size, 16 = NVFP4 block size
    return false;
  }
  if (k % group_size != 0) {
    return false;
  }
  const int64_t max_expanded_rows =
      raw_n_packed && weights_row_major
          ? ((sm >= 89 && group_size == 16 && n % 128 == 0 && k % 128 == 0) ? int64_t{65536}
                                                                            : kMaxProfiledExpandedRowsNvfp4KPacked)
          : kMaxProfiledExpandedRowsFp4;
  if (expanded_num_rows <= 0 || expanded_num_rows > max_expanded_rows) {
    return false;
  }
  if (n < kMinProfiledProblemDim || k < kMinProfiledProblemDim) {
    return false;
  }
  if (expanded_num_rows > kMaxProfiledExpandedRowsForSmallProblemDim &&
      (n < kMinProfiledProblemDimForExpandedRowsAbove4 || k < kMinProfiledProblemDimForExpandedRowsAbove4)) {
    return false;
  }
  if (raw_n_packed) {
    return group_size == 16 && n % 2 == 0;
  }
  if (sm80_pair_interleaved || Fp4MoeGemvUseInterleaved()) {
    // Interleaved path: ColumnMajorInterleaved (kInterleave = 4, kStepK = 32), fixed CtaN =
    // kInterleavedCtaN. Each block covers CtaN*kInterleave columns, and a complete interleaved
    // K-tile is kStepK*kThreadsPerInterleavedTile = 32*2 = 64 wide, so require
    // n % (CtaN*4) == 0 and k % 64 == 0. (gpt-oss-20b fc1 n=5760/k=2880 and fc2 n=2880/k=2880
    // both satisfy this.) `config` is ignored in this mode: CtaN/Threads are pinned to keep the
    // prepacked weight layout and the kernel dispatch in agreement.
    // The interleaved kStepK=32 tile is tied to the MXFP4 block-32 scale layout, so it only supports
    // group_size == 32; NVFP4 (block 16) must use the non-interleaved ColumnMajor path below.
    if (group_size != 32) {
      return false;
    }
    if (n % (kInterleavedCtaN * 4) != 0) {
      return false;
    }
    if (k % 64 != 0) {
      return false;
    }
    return true;
  }
  if (n % CtaNForConfig(config) != 0) {  // kInterleave = 1
    return false;
  }
  // StepK = 128 / activation_bits = 8; is_moe_gemv_fp4_supported requires k % group_size == 0 with
  // group_size >= 16 (16 for NVFP4, 32 for MXFP4), so k % 8 == 0 always holds.
  if (k % (128 / 16) != 0) {
    return false;
  }
  return true;
}

bool is_moe_gemv_fp4_sm80_layout_supported(int64_t n, int64_t k, int group_size) {
  // Same constraints the interleaved branch of is_moe_gemv_fp4_supported enforces, minus the
  // row-count bounds (which PrePack cannot know): the interleaved kStepK=32 tile is tied to the
  // MXFP4 block-32 scale layout, each block covers kInterleavedCtaN*kInterleave columns, and a
  // complete interleaved K-tile is kStepK*kThreadsPerInterleavedTile = 64 wide.
  return group_size == 32 && n % (kInterleavedCtaN * 4) == 0 && k % 64 == 0;
}

bool is_moe_gemv_fp4_supported(int sm, int64_t expanded_num_rows, int64_t n, int64_t k, int group_size,
                               MoeGemvConfig config) {
  return is_moe_gemv_fp4_supported(sm, expanded_num_rows, n, k, group_size, config,
                                   /*sm80_pair_interleaved=*/false, /*raw_n_packed=*/false);
}

bool is_moe_gemv_fp4_supported(int sm, int64_t expanded_num_rows, int64_t n, int64_t k, int group_size) {
  return is_moe_gemv_fp4_supported(sm, expanded_num_rows, n, k, group_size, MoeGemvConfig::kDefault);
}

bool is_moe_gemv_fp4_decode_image_available(int sm, bool is_fp16) {
  if (sm < 89) {
    return false;
  }
  const auto check_type = [&](auto type_tag) {
    using T = typename decltype(type_tag)::type;
    return QuerySm90DecodeKernelCaps(
        MoeGemvFp4DecodeKernel<T, true, false, 8, kDecodeK8Warps, kDecodeK8Batch, kDecodeK8MinBlocks>);
  };
  if (is_fp16) {
    return check_type(TypeTag<half>{});
  }
#ifdef ENABLE_BF16
  return check_type(TypeTag<__nv_bfloat16>{});
#else
  return false;
#endif
}

template <typename T>
void launch_moe_gemv_fp4_symmetric(const T* act, const uint8_t* weight, const T* scales,
                                   const uint8_t* raw_block_scales, const float* raw_global_scales,
                                   const T* bias, T* out,
                                   const int64_t* expert_first_token_offset, const int* permuted_row_to_expert,
                                   int num_experts, int64_t expanded_num_rows, int64_t n, int64_t k, int group_size,
                                   int sm, MoeGemvConfig config, bool sm80_pair_interleaved, bool raw_n_packed,
                                   cudaStream_t stream, bool weights_row_major, bool decode_scale_eligible,
                                   bool* decode_kernel_launched, bool programmatic_dependent_launch) {
  if (decode_kernel_launched != nullptr) {
    *decode_kernel_launched = false;
  }
  if (raw_n_packed) {
    ORT_ENFORCE(group_size == 16 || group_size == 32, "Raw FP4 GEMV requires group_size 16 (NVFP4) or 32 (MXFP4).");
    ORT_ENFORCE(raw_block_scales != nullptr && raw_global_scales != nullptr,
                "Raw FP4 GEMV requires block and global scales.");
    LaunchMoeGemvFp4RawNPacked<T, false>(
        act, weight, raw_block_scales, raw_global_scales, bias, out,
        expert_first_token_offset, permuted_row_to_expert, num_experts,
        expanded_num_rows, n, k, cutlass_kernels::ActivationParams{}, nullptr, expanded_num_rows, stream,
        weights_row_major, sm, decode_scale_eligible, decode_kernel_launched, programmatic_dependent_launch,
        group_size);
    return;
  }
  // Interleaved path: ColumnMajorInterleaved layout + dtype-conditional accumulation + smaller
  // CtaN. Taken either via the opt-in env knob or because the caller pre-packed a single
  // SM80-grouped-GEMM buffer (sm80_pair_interleaved) that this kernel un-permutes while decoding.
  // The prepacked fc2 weights are in the interleaved layout, so the kernel must match.
  // CtaN/Threads are pinned (config ignored) so weights and kernel always agree. AccT follows the
  // Fp4GemvAccT policy (fp16->fp16 accum, bf16->fp32 accum); HALFACC forces 16-bit for both.
  if (sm80_pair_interleaved || Fp4MoeGemvUseInterleaved()) {
    auto launch_interleaved = [&](auto details_tag) {
      using DetailsI = typename decltype(details_tag)::type;
      if (Fp4MoeGemvInterleavedHalfAccum()) {  // override: force 16-bit accum for all dtypes
        fiv::dispatch_moe_gemv_group_size<DetailsI, kInterleavedCtaN, kInterleavedThreads, T, T>(
            const_cast<T*>(act), const_cast<uint8_t*>(weight), const_cast<T*>(scales), const_cast<T*>(bias), out,
            expert_first_token_offset, permuted_row_to_expert, num_experts, expanded_num_rows, n, k, group_size,
            stream);
      } else {
        fiv::dispatch_moe_gemv_group_size<DetailsI, kInterleavedCtaN, kInterleavedThreads, T, Fp4GemvAccT<T>>(
            const_cast<T*>(act), const_cast<uint8_t*>(weight), const_cast<T*>(scales), const_cast<T*>(bias), out,
            expert_first_token_offset, permuted_row_to_expert, num_experts, expanded_num_rows, n, k, group_size,
            stream);
      }
    };
    if (sm80_pair_interleaved) {
      launch_interleaved(TypeTag<Fp4KernelDetailsSm80Pair<T>>{});
    } else {
      launch_interleaved(TypeTag<Fp4KernelDetailsInterleaved<T>>{});
    }
    return;
  }
  using Details = Fp4KernelDetails<T>;
  // AccT follows the Fp4GemvAccT policy (fp16->fp16 accum, bf16->fp32 accum): bf16 has only 7
  // mantissa bits, so 16-bit accumulation over K loses too much precision and fails tolerance
  // (e.g. NVFP4 block-16 decode at k=512). CtaN/Threads remain pure parallelization/tiling knobs
  // and the accumulation dtype is identical for every config, so every config computes the same
  // dot products; Threads additionally sets the K partition, so it perturbs the summation order.
  auto launch = [&](auto cta_n, auto threads) {
    fiv::dispatch_moe_gemv_group_size<Details, cta_n(), threads(), T, Fp4GemvAccT<T>>(
        const_cast<T*>(act), const_cast<uint8_t*>(weight), const_cast<T*>(scales), const_cast<T*>(bias), out,
        expert_first_token_offset, permuted_row_to_expert, num_experts, expanded_num_rows, n, k, group_size, stream);
  };
  if (config == MoeGemvConfig::kCtaN16) {
    launch([] { return kCtaN16; }, [] { return kDefaultThreads; });
  } else if (config == MoeGemvConfig::kThreads64) {
    launch([] { return kDefaultCtaN; }, [] { return kThreads64; });
  } else {
    launch([] { return kDefaultCtaN; }, [] { return kDefaultThreads; });
  }
}

template <typename T>
void launch_moe_gemv_fp4_symmetric_interleaved_swiglu(
    const T* act, const uint8_t* weight, const T* scales, const uint8_t* raw_block_scales,
    const float* raw_global_scales, const T* bias, T* out,
    const int64_t* expert_first_token_offset, const int* permuted_row_to_expert, int num_experts,
    int64_t expanded_num_rows, int64_t inter_size, int64_t k, int group_size, int sm,
    cutlass_kernels::ActivationParams activation_params, MoeGemvConfig config, bool sm80_pair_interleaved,
    bool raw_n_packed,
    const int* permuted_row_to_source_row, int64_t num_rows, cudaStream_t stream, bool weights_row_major,
    bool decode_scale_eligible, bool* decode_kernel_launched, bool programmatic_dependent_launch) {
  if (decode_kernel_launched != nullptr) {
    *decode_kernel_launched = false;
  }
  if (raw_n_packed) {
    ORT_ENFORCE(group_size == 16 || group_size == 32, "Raw FP4 GEMV requires group_size 16 (NVFP4) or 32 (MXFP4).");
    ORT_ENFORCE(raw_block_scales != nullptr && raw_global_scales != nullptr,
                "Raw FP4 GEMV requires block and global scales.");
    LaunchMoeGemvFp4RawNPacked<T, true>(
        act, weight, raw_block_scales, raw_global_scales, bias, out,
        expert_first_token_offset, permuted_row_to_expert, num_experts,
        expanded_num_rows, inter_size * 2, k, activation_params, permuted_row_to_source_row, num_rows, stream,
        weights_row_major, sm, decode_scale_eligible, decode_kernel_launched, programmatic_dependent_launch,
        group_size);
    return;
  }
  // Interleaved path: ColumnMajorInterleaved layout + dtype-conditional accumulation + smaller
  // CtaN, fusing SwiGLU. Taken either via the opt-in env knob or because the caller pre-packed a
  // single SM80-grouped-GEMM buffer (sm80_pair_interleaved). SwiGLU fusion is orthogonal to the
  // weight layout: it only concerns the fc1 output-column (gate/value) order, so both variants
  // fuse it identically. Takes precedence over the split-K path so the kernel matches the
  // prepacked fc1 weights. CtaN/Threads pinned (config ignored). AccT follows the Fp4GemvAccT
  // policy: fp16->fp16 accum since fp16's mantissa tolerates it; bf16->fp32 accum since 16-bit
  // accum fails bf16 tolerance. HALFACC forces 16-bit for both dtypes.
  if (sm80_pair_interleaved || Fp4MoeGemvUseInterleaved()) {
    auto launch_interleaved = [&](auto details_tag) {
      using DetailsI = typename decltype(details_tag)::type;
      if (Fp4MoeGemvInterleavedHalfAccum()) {  // override: force 16-bit accum for all dtypes
        fiv::dispatch_moe_gemv_interleaved_swiglu_group_size<DetailsI, kInterleavedCtaN, kInterleavedThreads, T, T>(
            const_cast<T*>(act), const_cast<uint8_t*>(weight), const_cast<T*>(scales), const_cast<T*>(bias), out,
            expert_first_token_offset, permuted_row_to_expert, num_experts, expanded_num_rows, inter_size, k,
            group_size, activation_params, permuted_row_to_source_row, static_cast<int>(num_rows), stream);
      } else {
        fiv::dispatch_moe_gemv_interleaved_swiglu_group_size<DetailsI, kInterleavedCtaN, kInterleavedThreads, T,
                                                             Fp4GemvAccT<T>>(
            const_cast<T*>(act), const_cast<uint8_t*>(weight), const_cast<T*>(scales), const_cast<T*>(bias), out,
            expert_first_token_offset, permuted_row_to_expert, num_experts, expanded_num_rows, inter_size, k,
            group_size, activation_params, permuted_row_to_source_row, static_cast<int>(num_rows), stream);
      }
    };
    if (sm80_pair_interleaved) {
      launch_interleaved(TypeTag<Fp4KernelDetailsSm80Pair<T>>{});
    } else {
      launch_interleaved(TypeTag<Fp4KernelDetailsInterleaved<T>>{});
    }
    return;
  }
  using Details = Fp4KernelDetails<T>;
  // AccT follows the Fp4GemvAccT policy (fp16->fp16, bf16->fp32); see launch_moe_gemv_fp4_symmetric.
  // The accumulation dtype is fixed across the CtaN/Threads sweep; Threads still changes the K
  // partition, so it is a tiling knob, not a bit-exact one.
  auto launch = [&](auto cta_n, auto threads) {
    fiv::dispatch_moe_gemv_interleaved_swiglu_group_size<Details, cta_n(), threads(), T, Fp4GemvAccT<T>>(
        const_cast<T*>(act), const_cast<uint8_t*>(weight), const_cast<T*>(scales), const_cast<T*>(bias), out,
        expert_first_token_offset, permuted_row_to_expert, num_experts, expanded_num_rows, inter_size, k, group_size,
        activation_params, permuted_row_to_source_row, static_cast<int>(num_rows), stream);
  };
  if (config == MoeGemvConfig::kCtaN16) {
    launch([] { return kCtaN16; }, [] { return kDefaultThreads; });
  } else if (config == MoeGemvConfig::kThreads64) {
    launch([] { return kDefaultCtaN; }, [] { return kThreads64; });
  } else {
    launch([] { return kDefaultCtaN; }, [] { return kDefaultThreads; });
  }
}

template <typename T>
void launch_moe_gemv_fp4_raw_n_packed_rows(const T* act, const uint8_t* weight, const uint8_t* raw_block_scales,
                                           const float* raw_global_scales, T* out, const int* permuted_row_to_expert,
                                           int num_experts, int64_t expanded_num_rows, int64_t n, int64_t k,
                                           int group_size, const int* permuted_row_to_source_row, int64_t num_rows,
                                           int sm, cudaStream_t stream) {
  ORT_ENFORCE(group_size == 16 || group_size == 32, "Raw FP4 GEMV requires group_size 16 (NVFP4) or 32 (MXFP4).");
  ORT_ENFORCE(raw_block_scales != nullptr && raw_global_scales != nullptr && permuted_row_to_source_row != nullptr &&
                  num_rows > 0,
              "Raw FP4 GEMV with a source-row map requires block and global scales and the map.");
  LaunchMoeGemvFp4RawNPacked<T, false>(
      act, weight, raw_block_scales, raw_global_scales, nullptr, out, nullptr, permuted_row_to_expert, num_experts,
      expanded_num_rows, n, k, cutlass_kernels::ActivationParams{}, permuted_row_to_source_row, num_rows, stream,
      /*weights_row_major=*/false, sm, false, nullptr, false, group_size);
}

template void launch_moe_gemv_fp4_raw_n_packed_rows<half>(const half*, const uint8_t*, const uint8_t*, const float*,
                                                          half*, const int*, int, int64_t, int64_t, int64_t, int,
                                                          const int*, int64_t, int, cudaStream_t);
#ifdef ENABLE_BF16
template void launch_moe_gemv_fp4_raw_n_packed_rows<__nv_bfloat16>(const __nv_bfloat16*, const uint8_t*,
                                                                   const uint8_t*, const float*, __nv_bfloat16*,
                                                                   const int*, int, int64_t, int64_t, int64_t, int,
                                                                   const int*, int64_t, int, cudaStream_t);
#endif

template void launch_moe_gemv_fp4_symmetric<half>(
    const half*, const uint8_t*, const half*, const uint8_t*, const float*, const half*, half*,
    const int64_t*, const int*, int,
    int64_t, int64_t, int64_t, int, int, MoeGemvConfig, bool, bool, cudaStream_t, bool, bool, bool*, bool);
template void launch_moe_gemv_fp4_symmetric_interleaved_swiglu<half>(
    const half*, const uint8_t*, const half*, const uint8_t*, const float*, const half*, half*,
    const int64_t*, const int*, int,
    int64_t, int64_t, int64_t, int, int, cutlass_kernels::ActivationParams, MoeGemvConfig, bool, bool,
    const int*, int64_t, cudaStream_t, bool, bool, bool*, bool);
#ifdef ENABLE_BF16
template void launch_moe_gemv_fp4_symmetric<__nv_bfloat16>(
    const __nv_bfloat16*, const uint8_t*, const __nv_bfloat16*, const uint8_t*, const float*,
    const __nv_bfloat16*, __nv_bfloat16*,
    const int64_t*, const int*, int, int64_t, int64_t, int64_t, int, int, MoeGemvConfig, bool, bool, cudaStream_t,
    bool, bool, bool*, bool);
template void launch_moe_gemv_fp4_symmetric_interleaved_swiglu<__nv_bfloat16>(
    const __nv_bfloat16*, const uint8_t*, const __nv_bfloat16*, const uint8_t*, const float*,
    const __nv_bfloat16*, __nv_bfloat16*,
    const int64_t*, const int*, int, int64_t, int64_t, int64_t, int, int, cutlass_kernels::ActivationParams,
    MoeGemvConfig, bool, bool, const int*, int64_t, cudaStream_t, bool, bool, bool*, bool);
#endif

}  // namespace moe_gemv
}  // namespace kernels
}  // namespace onnxruntime::llm
