// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/llm/moe_gemm/moe_nvfp4_prefill.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <type_traits>

#include "contrib_ops/cuda/llm/common/global_access_sm120.cuh"
#include "core/common/common.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime::llm::kernels::moe_nvfp4_prefill {
namespace {

using common::LoadGlobal32;

constexpr int kTileRoutes = 64;    // routes per tile, the N side of the MMA
constexpr int kUnitsPerWarp = 32;  // weight rows a warp computes at a time, the M side of the MMA
constexpr int kStepValues = 64;    // K values per MMA
constexpr int kBlockValues = 16;   // K values per NVFP4 block scale
constexpr int kStageSteps = 4;     // K steps per weight load: 256 codes, one 128-byte line of a weight row
constexpr int kStageValues = kStageSteps * kStepValues;
constexpr int kLineBytes = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

constexpr int kMaxSharedMemoryBytes = 101376;  // the per-block limit of SM 12.0 and 12.1

// Shared memory of a thread block: the quantized rows of its routes, the quantized activation (one K step of FC2 per 64
// units) and a transpose buffer of one K step x 8 rows x 4 steps per warp.
__host__ __device__ constexpr int RowScaleOffset(int hidden_size) { return kTileRoutes * hidden_size / 2; }
__host__ __device__ constexpr int ActivationOffset(int hidden_size) {
  return RowScaleOffset(hidden_size) + kTileRoutes * hidden_size / kBlockValues;
}
__host__ __device__ constexpr int ActivationScaleOffset(int hidden_size, int inter_size) {
  return ActivationOffset(hidden_size) + kTileRoutes * inter_size / 2;
}
__host__ __device__ constexpr int TransposeOffset(int hidden_size, int inter_size) {
  return ActivationScaleOffset(hidden_size, inter_size) + kTileRoutes * inter_size / kBlockValues;
}
constexpr int kTransposeBytes = 8 * kLineBytes;
constexpr int SharedMemoryBytes(int hidden_size, int inter_size) {
  return TransposeOffset(hidden_size, inter_size) + kWarps * kTransposeBytes;
}

struct Tile {
  int expert;
  int first_route;
  int num_routes;
  int reserved;
};

// Bytes of one quantized row: the codes in MMA fragment order, then one E4M3 scale per 16 values.
__host__ __device__ constexpr int QuantizedRowBytes(int hidden_size) {
  return hidden_size / 2 + hidden_size / kBlockValues;
}

int64_t MaxTiles(int64_t num_routes, int64_t num_experts) {
  // sum(ceil(routes_e / 64)) <= (sum(routes_e) + 63 * experts) / 64
  return (num_routes + (kTileRoutes - 1) * num_experts) / kTileRoutes;
}

template <typename T>
struct Vec2;
template <>
struct Vec2<__nv_bfloat16> {
  __device__ __forceinline__ static uint32_t Pack(float low, float high) {
    uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(high), "f"(low));
    return packed;
  }
  __device__ __forceinline__ static float2 Unpack(uint32_t packed) {
    return make_float2(__uint_as_float(packed << 16), __uint_as_float(packed & 0xFFFF0000u));
  }
  __device__ __forceinline__ static uint32_t Max(uint32_t a, uint32_t b) {
    uint32_t result;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
    return result;
  }
};
template <>
struct Vec2<half> {
  __device__ __forceinline__ static uint32_t Pack(float low, float high) {
    uint32_t packed;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(high), "f"(low));
    return packed;
  }
  __device__ __forceinline__ static float2 Unpack(uint32_t packed) {
    return __half22float2(*reinterpret_cast<const half2*>(&packed));
  }
  __device__ __forceinline__ static uint32_t Max(uint32_t a, uint32_t b) {
    uint32_t result;
    asm("max.f16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
    return result;
  }
};

__device__ __forceinline__ void CopyAsync16(uint32_t shared_address, const uint8_t* source) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(shared_address), "l"(source) : "memory");
}

__device__ __forceinline__ void CommitCopies() { asm volatile("cp.async.commit_group;" ::: "memory"); }

template <int Pending>
__device__ __forceinline__ void WaitCopies() {
  asm volatile("cp.async.wait_group %0;" : : "n"(Pending) : "memory");
}

__device__ __forceinline__ void WarpBarrier() { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }

// Half of the fragments of 16 weight rows x 64 codes: matrix 0 is rows 0-7 and matrix 1 rows 8-15 of 32 codes. The pair
// lands in two neighboring registers of the MMA operand.
__device__ __forceinline__ void LoadWeightFragments(uint32_t& upper_rows, uint32_t& lower_rows, uint32_t shared_address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(upper_rows), "=r"(lower_rows) : "r"(shared_address));
}

__device__ __forceinline__ void StoreShared16(uint32_t shared_address, const uint32_t* words) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
               : : "r"(shared_address), "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]) : "memory");
}

// accumulators += (16 x 64 E2M1 weights) * (64 x 8 E2M1 rows) with one E4M3 scale per 16 values on both sides.
__device__ __forceinline__ void MultiplyAccumulate(float (&accumulators)[4], const uint32_t (&weights)[4], uint2 rows,
                                                   uint32_t weight_scales, uint32_t row_scales) {
  const uint16_t zero = 0;
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %12}, {%11}, {%12, %12};"
      : "+f"(accumulators[0]), "+f"(accumulators[1]), "+f"(accumulators[2]), "+f"(accumulators[3])
      : "r"(weights[0]), "r"(weights[1]), "r"(weights[2]), "r"(weights[3]), "r"(rows.x), "r"(rows.y),
        "r"(weight_scales), "r"(row_scales), "h"(zero));
}

__device__ __forceinline__ float ReciprocalApprox(float value) {
  float result;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

// Eight FP32 values to eight E2M1 codes, value i in nibble i.
__device__ __forceinline__ uint32_t ToE2M1(const float (&values)[8]) {
  uint32_t codes;
  asm("{\n"
      ".reg .b8 byte0, byte1, byte2, byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}"
      : "=r"(codes)
      : "f"(values[0]), "f"(values[1]), "f"(values[2]), "f"(values[3]), "f"(values[4]), "f"(values[5]), "f"(values[6]),
        "f"(values[7]));
  return codes;
}

// The NVFP4 block scale for a block whose largest magnitude is block_max, and the multiplier that maps the block to
// E2M1. The arithmetic is that of cvt_warp_fp16_to_fp4 with a global scale of 1.
struct BlockScale {
  float inverse_max_code = ReciprocalApprox(6.0f);
  float inverse_global_scale = ReciprocalApprox(1.0f);

  __device__ __forceinline__ uint32_t operator()(float block_max, float& multiplier) const {
    const float scale = block_max * inverse_max_code;
    const __nv_fp8_e4m3 code = static_cast<__nv_fp8_e4m3>(scale);
    multiplier = scale != 0.0f ? ReciprocalApprox(static_cast<float>(code) * inverse_global_scale) : 0.0f;
    return code.__x;
  }
};

// gate * sigmoid(gate) * linear. The reciprocal is the refinement step of the IEEE division without its slow path, which
// only denominators above 2^126 need. The sigmoid is subnormal there, and an approximation will do: the product only
// matters if FC1 has overflowed, and then it must be infinite and not NaN.
__device__ __forceinline__ float SwiGlu(float gate, float linear) {
  const float denominator = 1.0f + expf(-gate);
  const float approximation = ReciprocalApprox(denominator);
  const float error = __fmaf_rn(-denominator, approximation, 1.0f);
  const float sigmoid = denominator < 0x1p126f ? __fmaf_rn(approximation, error, approximation)
                                               : ReciprocalApprox(denominator * 0x1p-32f) * 0x1p-32f;
  return (gate == -CUDART_INF_F ? 0.0f : gate * sigmoid) * linear;
}

// Position of the 4-byte word with values 8 * group .. 8 * group + 7 within the 32 bytes of a K step. A lane's MMA
// fragments (values 8t..8t+7 and 32+8t..39+8t) are then one 8-byte load at 8 * t.
__device__ __forceinline__ constexpr int FragmentWord(int group) { return (group & 3) * 2 + (group >> 2); }

// Quantizes every token once: one thread block per row, eight values per thread.
template <typename T>
__global__ void __launch_bounds__(kThreads) QuantizeRowsNvfp4Kernel(const T* input, uint8_t* quantized, int hidden_size) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const BlockScale block_scale;
  const uint4* source = reinterpret_cast<const uint4*>(input + static_cast<size_t>(blockIdx.x) * hidden_size);
  uint8_t* row = quantized + static_cast<size_t>(blockIdx.x) * QuantizedRowBytes(hidden_size);
  for (int group = static_cast<int>(threadIdx.x); group < hidden_size / 8; group += kThreads) {
    const uint4 packed = source[group];
    const float2 pairs[4] = {Vec2<T>::Unpack(packed.x), Vec2<T>::Unpack(packed.y), Vec2<T>::Unpack(packed.z),
                             Vec2<T>::Unpack(packed.w)};
    float block_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      block_max = fmaxf(block_max, fmaxf(fabsf(pairs[i].x), fabsf(pairs[i].y)));
    }
    block_max = fmaxf(block_max, __shfl_xor_sync(0xFFFFFFFFu, block_max, 1));
    float multiplier;
    const uint32_t scale = block_scale(block_max, multiplier);
    if ((group & 1) == 0) {
      row[hidden_size / 2 + (group >> 1)] = static_cast<uint8_t>(scale);
    }
    float values[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      values[2 * i] = pairs[i].x * multiplier;
      values[2 * i + 1] = pairs[i].y * multiplier;
    }
    reinterpret_cast<uint32_t*>(row)[(group >> 3) * 8 + FragmentWord(group & 7)] = ToE2M1(values);
  }
  asm volatile("griddepcontrol.launch_dependents;");
}

// Cuts every expert's routes into tiles of at most kTileRoutes. Unused entries of the list get num_routes = 0.
__global__ void __launch_bounds__(kThreads) PlanTilesKernel(const int64_t* expert_first_route, Tile* tiles,
                                                            int num_experts, int max_tiles) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  extern __shared__ int first_tile[];  // [num_experts + 1]
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < num_experts; e += kThreads) {
    const int routes = static_cast<int>(expert_first_route[e + 1] - expert_first_route[e]);
    first_tile[e + 1] = (routes + kTileRoutes - 1) / kTileRoutes;
  }
  __syncthreads();
  if (tid == 0) {
    first_tile[0] = 0;
    for (int e = 0; e < num_experts; ++e) {
      first_tile[e + 1] += first_tile[e];
    }
  }
  __syncthreads();
  for (int e = tid; e < num_experts; e += kThreads) {
    const int begin = static_cast<int>(expert_first_route[e]);
    const int end = static_cast<int>(expert_first_route[e + 1]);
    for (int i = 0; i < first_tile[e + 1] - first_tile[e]; ++i) {
      const int first = begin + i * kTileRoutes;
      *reinterpret_cast<int4*>(tiles + first_tile[e] + i) = make_int4(e, first, min(kTileRoutes, end - first), 0);
    }
  }
  for (int i = first_tile[num_experts] + tid; i < max_tiles; i += kThreads) {
    *reinterpret_cast<int4*>(tiles + i) = make_int4(0, 0, 0, 0);
  }
  asm volatile("griddepcontrol.launch_dependents;");
}

struct KernelArgs {
  const Tile* tiles;
  const uint8_t* quantized_rows;
  const uint8_t* fc1_weights;
  const uint8_t* fc1_scales;
  const float* fc1_global_scales;
  const uint8_t* fc2_weights;
  const uint8_t* fc2_scales;
  const float* fc2_global_scales;
  const int* permuted_row_to_unpermuted_row;
  void* expert_output;
  int num_rows;
  int hidden_size;
  int inter_size;
};

// Streams the weight rows of one product (FC1 or FC2) through the registers of one warp, kUnitsPerWarp rows at a time.
// A load covers one 128-byte line of each row, which is what keeps device memory at full speed, and the next line is in
// flight while the MMAs of the current one run. The rows (or the activation) the weights are multiplied with sit in shared
// memory, so no warp has to wait for another one.
struct WeightStream {
  const uint8_t* codes;   // first weight row of the expert, this lane's 32 bytes of a line
  const uint8_t* scales;  // first scale row of the expert
  int code_stride;        // bytes per weight row
  int scale_stride;
  int g;
  int t;
  uint32_t transpose;  // shared-memory address of the warp's transpose buffer

  uint32_t raw_codes[4][8];  // rows 8q + g, K step t of the stage in flight
  uint32_t raw_scales[8];    // row 16 * (t / 2) + 8 * (t % 2) + g, 8 K steps

  __device__ __forceinline__ void IssueCodes(int unit_tile, int stage) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int row = unit_tile * kUnitsPerWarp + 8 * q + g;
      LoadGlobal32(raw_codes[q], codes + static_cast<size_t>(row) * code_stride + stage * kLineBytes + t * 32);
    }
  }
  __device__ __forceinline__ void IssueScales(int unit_tile, int stage_pair) {
    const int row = unit_tile * kUnitsPerWarp + 16 * (t >> 1) + 8 * (t & 1) + g;
    LoadGlobal32(raw_scales, scales + static_cast<size_t>(row) * scale_stride + stage_pair * 32);
  }

  // Lane (g, t) holds K step t of its rows; the MMA wants codes 8t..8t+7 and 32+8t..39+8t of every step. The transpose
  // buffer takes one half (32 codes) of the 4 steps of an m16 tile at a time: [step][row][16 bytes].
  __device__ __forceinline__ void TakeCodes(uint32_t (&fragments)[kStageSteps][2][4]) {
    const uint32_t store = transpose + (t * 16 + g) * 16;
    const uint32_t load = transpose + ((4 * g + t) & 15) * 16;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        WarpBarrier();
        StoreShared16(store, &raw_codes[2 * m][4 * half]);
        StoreShared16(store + 128, &raw_codes[2 * m + 1][4 * half]);
        WarpBarrier();
#pragma unroll
        for (int step = 0; step < kStageSteps; ++step) {
          LoadWeightFragments(fragments[step][m][2 * half], fragments[step][m][2 * half + 1], load + step * 256);
        }
      }
    }
  }
  // The MMA wants, in lane (g, t), the four block scales of row 8 * (t % 2) + g for both m16 tiles.
  __device__ __forceinline__ void TakeScales(uint32_t (&step_scales)[2 * kStageSteps][2]) {
#pragma unroll
    for (int i = 0; i < 2 * kStageSteps; ++i) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, raw_scales[i], 2);
      step_scales[i][0] = (t & 2) ? other : raw_scales[i];
      step_scales[i][1] = (t & 2) ? raw_scales[i] : other;
    }
  }
};

// Multiplies every kWarps-th group of kUnitsPerWarp weight rows, starting at this warp's index, with N8 * 8 rows of the
// tile. The caller has issued the loads of the first group. load_rows(step, n, codes, scales) returns the row fragments of
// n8 tile n; finish(unit_tile, accumulators) stores the result of a group.
template <int N8, typename LoadRows, typename Finish>
__device__ __forceinline__ void MultiplyRows(WeightStream& stream, int warp, int unit_tiles, int stages,
                                             LoadRows&& load_rows, Finish&& finish) {
  for (int unit_tile = warp; unit_tile < unit_tiles; unit_tile += kWarps) {
    float accumulators[2][N8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int n = 0; n < N8; ++n) {
        accumulators[m][n][0] = accumulators[m][n][1] = accumulators[m][n][2] = accumulators[m][n][3] = 0.0f;
      }
    }
    for (int pair = 0; pair < stages / 2; ++pair) {
      uint32_t step_scales[2 * kStageSteps][2];
      stream.TakeScales(step_scales);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t fragments[kStageSteps][2][4];
        stream.TakeCodes(fragments);
        const int next_stage = 2 * pair + half + 1;
        if (next_stage < stages) {
          stream.IssueCodes(unit_tile, next_stage);
          if (half == 1) {
            stream.IssueScales(unit_tile, pair + 1);
          }
        } else if (unit_tile + kWarps < unit_tiles) {
          stream.IssueCodes(unit_tile + kWarps, 0);
          stream.IssueScales(unit_tile + kWarps, 0);
        }
#pragma unroll
        for (int s = 0; s < kStageSteps; ++s) {
          const int step = (2 * pair + half) * kStageSteps + s;
#pragma unroll
          for (int n = 0; n < N8; ++n) {
            uint2 rows;
            uint32_t row_scales;
            load_rows(step, n, rows, row_scales);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              MultiplyAccumulate(accumulators[m][n], fragments[s][m], rows, step_scales[half * kStageSteps + s][m],
                                 row_scales);
            }
          }
        }
      }
    }
    finish(unit_tile, accumulators);
  }
}

// FC1, SwiGLU and FC2 of one expert for up to N8 * 8 routes.
template <typename T, int N8>
__device__ __forceinline__ void ComputeTile(const KernelArgs& args, uint8_t* shared, int expert, int first_route,
                                            int num_routes) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int warp = tid >> 5;
  const int hidden = args.hidden_size;
  const int inter = args.inter_size;

  const uint32_t shared_base = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
  const uint8_t* row_codes = shared;
  const uint8_t* row_scales = shared + RowScaleOffset(hidden);
  uint8_t* activation_codes = shared + ActivationOffset(hidden);
  uint8_t* activation_scales = shared + ActivationScaleOffset(hidden, inter);

  // ---- The tile's quantized rows: [K step][route][32 bytes] of codes, [4 K steps][route][16 bytes] of block scales. ----
  // Eight threads copy one 128-byte line of a route.
#pragma unroll
  for (int half = 0; half < N8 / 4; ++half) {
    const int column = half * 32 + (tid >> 3);
    const int chunk = tid & 7;
    const uint32_t code_target = shared_base + ((chunk >> 1) * kTileRoutes + column) * 32 + (chunk & 1) * 16;
    const int code_lines = hidden / 2 / kLineBytes;
    const uint32_t scale_target = shared_base + RowScaleOffset(hidden) + (chunk * kTileRoutes + column) * 16;
    const int scale_lines = hidden / kBlockValues / kLineBytes;
    if (column < num_routes) {
      const int row = args.permuted_row_to_unpermuted_row[first_route + column] % args.num_rows;
      const uint8_t* source = args.quantized_rows + static_cast<size_t>(row) * QuantizedRowBytes(hidden) + chunk * 16;
      for (int line = 0; line < code_lines; ++line) {
        CopyAsync16(code_target + line * kStageSteps * kTileRoutes * 32, source + line * kLineBytes);
      }
      for (int line = 0; line < scale_lines; ++line) {
        CopyAsync16(scale_target + line * 8 * kTileRoutes * 16, source + (code_lines + line) * kLineBytes);
      }
    } else {
      // The MMAs multiply the columns without a route as well. Zeros give them zero activations and scales for FC2.
      const uint32_t zeros[4] = {0u, 0u, 0u, 0u};
      for (int line = 0; line < code_lines; ++line) {
        StoreShared16(code_target + line * kStageSteps * kTileRoutes * 32, zeros);
      }
      for (int line = 0; line < scale_lines; ++line) {
        StoreShared16(scale_target + line * 8 * kTileRoutes * 16, zeros);
      }
    }
  }
  CommitCopies();

  WeightStream stream;
  stream.g = g;
  stream.t = t;
  stream.transpose = shared_base + TransposeOffset(hidden, inter) + warp * kTransposeBytes;

  // ---- FC1 + SwiGLU + quantization ----
  const int fc1_units = 2 * inter;
  stream.codes = args.fc1_weights + static_cast<size_t>(expert) * fc1_units * (hidden / 2);
  stream.scales = args.fc1_scales + static_cast<size_t>(expert) * fc1_units * (hidden / kBlockValues);
  stream.code_stride = hidden / 2;
  stream.scale_stride = hidden / kBlockValues;
  const float fc1_scale = args.fc1_global_scales[expert];
  const BlockScale block_scale;
  stream.IssueCodes(warp, 0);
  stream.IssueScales(warp, 0);
  WaitCopies<0>();
  __syncthreads();
  MultiplyRows<N8>(
      stream, warp, fc1_units / kUnitsPerWarp, hidden / kStageValues,
      [&](int step, int n, uint2& rows, uint32_t& scales) {
        const int column = 8 * n + g;
        rows = *reinterpret_cast<const uint2*>(row_codes + (step * kTileRoutes + column) * 32 + t * 8);
        scales = *reinterpret_cast<const uint32_t*>(row_scales + ((step >> 2) * kTileRoutes + column) * 16 + (step & 3) * 4);
      },
      [&](int unit_tile, const float (&accumulators)[2][N8][4]) {
        // Rows 2u and 2u + 1 are the gate and the linear part of unit u. A lane holds rows g and g + 8 of an m16 tile;
        // after one exchange with its neighbor, even lanes own unit g / 2 and odd lanes unit 4 + g / 2.
        const bool odd = (g & 1) != 0;
        uint32_t activation[2][N8];  // columns 2t and 2t + 1
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
          for (int n = 0; n < N8; ++n) {
            const uint32_t low = Vec2<T>::Pack(fc1_scale * accumulators[m][n][0], fc1_scale * accumulators[m][n][1]);
            const uint32_t high = Vec2<T>::Pack(fc1_scale * accumulators[m][n][2], fc1_scale * accumulators[m][n][3]);
            const uint32_t received = __shfl_xor_sync(0xFFFFFFFFu, odd ? low : high, 4);
            const float2 gate = Vec2<T>::Unpack(odd ? received : low);
            const float2 linear = Vec2<T>::Unpack(odd ? high : received);
            activation[m][n] = Vec2<T>::Pack(SwiGlu(gate.x, linear.x), SwiGlu(gate.y, linear.y));
          }
        }

        // The group's 16 units are one NVFP4 block per route, spread over the 8 lanes of one t and the 2 m16 tiles. Four
        // groups are one K step of FC2.
        const int fc2_step = unit_tile >> 2;
        const int block = unit_tile & 3;
#pragma unroll
        for (int pair = 0; pair < N8 / 2; ++pair) {
          float multipliers[2][2];
          uint32_t scale_codes = 0u;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int n = 2 * pair + i;
            uint32_t block_max = Vec2<T>::Max(activation[0][n] & 0x7FFF7FFFu, activation[1][n] & 0x7FFF7FFFu);
            block_max = Vec2<T>::Max(block_max, __shfl_xor_sync(0xFFFFFFFFu, block_max, 4));
            block_max = Vec2<T>::Max(block_max, __shfl_xor_sync(0xFFFFFFFFu, block_max, 8));
            block_max = Vec2<T>::Max(block_max, __shfl_xor_sync(0xFFFFFFFFu, block_max, 16));
            const float2 maxima = Vec2<T>::Unpack(block_max);
            scale_codes |= block_scale(maxima.x, multipliers[i][0]) << (16 * i);
            scale_codes |= block_scale(maxima.y, multipliers[i][1]) << (16 * i + 8);
          }
          if (g < 4) {
            const int column = 16 * pair + 8 * (g >> 1) + 2 * t + (g & 1);
            activation_scales[(fc2_step * kTileRoutes + column) * 4 + block] = static_cast<uint8_t>(scale_codes >> (8 * g));
          }

          // Nibble k = 4 * n8 + 2 * column parity + m16 of this lane; an 8 x 8 nibble transpose over the lanes of one t
          // then gives lane g the eight units of (n8, parity, m16) = g.
          float values[8];
#pragma unroll
          for (int k = 0; k < 8; k += 4) {
            const int i = k >> 2;
            const float2 first = Vec2<T>::Unpack(activation[0][2 * pair + i]);
            const float2 second = Vec2<T>::Unpack(activation[1][2 * pair + i]);
            values[k] = first.x * multipliers[i][0];
            values[k + 1] = second.x * multipliers[i][0];
            values[k + 2] = first.y * multipliers[i][1];
            values[k + 3] = second.y * multipliers[i][1];
          }
          uint32_t word = ToE2M1(values);
          uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, word, 4);
          word = (g & 1) ? ((word & 0xF0F0F0F0u) | ((other >> 4) & 0x0F0F0F0Fu))
                         : ((word & 0x0F0F0F0Fu) | ((other << 4) & 0xF0F0F0F0u));
          other = __shfl_xor_sync(0xFFFFFFFFu, word, 8);
          word = (g & 2) ? ((word & 0xFF00FF00u) | ((other >> 8) & 0x00FF00FFu))
                         : ((word & 0x00FF00FFu) | ((other << 8) & 0xFF00FF00u));
          other = __shfl_xor_sync(0xFFFFFFFFu, word, 16);
          word = (g & 4) ? ((word & 0xFFFF0000u) | (other >> 16)) : ((word & 0x0000FFFFu) | (other << 16));
          // Nibble j came from lane j, which owns unit j / 2 (even j) or 4 + j / 2 (odd j): even nibbles first, then odd.
          auto even_nibbles = [](uint32_t x) {
            x &= 0x0F0F0F0Fu;
            x = (x | (x >> 4)) & 0x00FF00FFu;
            return (x | (x >> 8)) & 0x0000FFFFu;
          };
          word = even_nibbles(word) | (even_nibbles(word >> 4) << 16);
          const int column = 16 * pair + 8 * (g >> 2) + 2 * t + ((g >> 1) & 1);
          reinterpret_cast<uint32_t*>(activation_codes + (fc2_step * kTileRoutes + column) * 32)[FragmentWord(
              2 * block + (g & 1))] = word;
        }
      });

  // ---- FC2 ----
  stream.codes = args.fc2_weights + static_cast<size_t>(expert) * hidden * (inter / 2);
  stream.scales = args.fc2_scales + static_cast<size_t>(expert) * hidden * (inter / kBlockValues);
  stream.code_stride = inter / 2;
  stream.scale_stride = inter / kBlockValues;
  const float fc2_scale = args.fc2_global_scales[expert];
  T* output = static_cast<T*>(args.expert_output) + static_cast<size_t>(first_route) * hidden;
  stream.IssueCodes(warp, 0);
  stream.IssueScales(warp, 0);
  __syncthreads();
  MultiplyRows<N8>(
      stream, warp, hidden / kUnitsPerWarp, inter / kStageValues,
      [&](int step, int n, uint2& rows, uint32_t& scales) {
        const int column = step * kTileRoutes + 8 * n + g;
        rows = *reinterpret_cast<const uint2*>(activation_codes + column * 32 + t * 8);
        scales = *reinterpret_cast<const uint32_t*>(activation_scales + column * 4);
      },
      [&](int unit_tile, const float (&accumulators)[2][N8][4]) {
        // For one n8 tile and t, eight lanes hold rows g, g + 8, g + 16 and g + 24 of columns 2t and 2t + 1. An 8 x 8
        // transpose of these 16-bit values gives a lane eight consecutive rows of one column, a single 16-byte store.
        const bool g0 = (g & 1) != 0;
        const bool g1 = (g & 2) != 0;
        const bool g2 = (g & 4) != 0;
        T* group_output = output + unit_tile * kUnitsPerWarp + 16 * ((g >> 1) & 1) + 8 * (g & 1);
#pragma unroll
        for (int n = 0; n < N8; ++n) {
          uint32_t words[4];  // [column parity][m16] with rows g (low half) and g + 8 (high half)
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const float (&values)[4] = accumulators[w & 1][n];
            words[w] = Vec2<T>::Pack(fc2_scale * values[w >> 1], fc2_scale * values[(w >> 1) + 2]);
          }
#pragma unroll
          for (int w = 0; w < 4; w += 2) {
            const uint32_t received =
                __shfl_xor_sync(0xFFFFFFFFu, __byte_perm(words[w], words[w + 1], g0 ? 0x5410u : 0x7632u), 4);
            words[w] = g0 ? __byte_perm(received, words[w], 0x7610u) : __byte_perm(words[w], received, 0x5410u);
            words[w + 1] =
                g0 ? __byte_perm(received, words[w + 1], 0x7632u) : __byte_perm(words[w + 1], received, 0x7610u);
          }
#pragma unroll
          for (int w = 0; w < 4; w += 2) {
            const uint32_t received = __shfl_xor_sync(0xFFFFFFFFu, g1 ? words[w] : words[w + 1], 8);
            words[w] = g1 ? received : words[w];
            words[w + 1] = g1 ? words[w + 1] : received;
          }
#pragma unroll
          for (int w = 0; w < 2; ++w) {
            const uint32_t received = __shfl_xor_sync(0xFFFFFFFFu, g2 ? words[w] : words[w + 2], 16);
            words[w] = g2 ? received : words[w];
            words[w + 2] = g2 ? words[w + 2] : received;
          }
          const int column = 8 * n + 2 * t + (g >> 2);
          if (column < num_routes) {
            *reinterpret_cast<uint4*>(group_output + static_cast<size_t>(column) * hidden) =
                make_uint4(words[0], words[1], words[2], words[3]);
          }
        }
      });
}

// One thread block fills an SM.
template <typename T>
__global__ void __launch_bounds__(kThreads, 1) ExpertTileKernel(const KernelArgs args) {
  extern __shared__ __align__(16) uint8_t shared[];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int4 tile = *reinterpret_cast<const int4*>(args.tiles + blockIdx.x);
  if (tile.z > kTileRoutes / 2) {
    ComputeTile<T, kTileRoutes / 8>(args, shared, tile.x, tile.y, tile.z);
  } else if (tile.z > 0) {
    ComputeTile<T, kTileRoutes / 16>(args, shared, tile.x, tile.y, tile.z);
  }
}

// Launches a kernel that may start while the previous kernel of the stream still runs, and that waits for its results with
// griddepcontrol.wait. An older driver can reject the attribute for that. A plain launch gives the same result: the kernel
// then starts after the previous one, and its wait returns at once.
template <typename Kernel, typename... Args>
void LaunchWithPdl(Kernel kernel, unsigned grid, int threads, size_t shared_bytes, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = threads;
  config.dynamicSmemBytes = shared_bytes;
  config.stream = stream;
  cudaLaunchAttribute attribute[1]{};
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attribute;
  config.numAttrs = 1;
  cudaError_t status = cudaLaunchKernelEx(&config, kernel, args...);
  if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported ||
      status == cudaErrorCallRequiresNewerDriver) {
    static_cast<void>(cudaGetLastError());
    config.numAttrs = 0;
    status = cudaLaunchKernelEx(&config, kernel, args...);
  }
  CUDA_CALL_THROW(status);
}

size_t QuantizedRowsBytes(int64_t num_rows, int64_t hidden_size) {
  const size_t bytes = static_cast<size_t>(num_rows) * QuantizedRowBytes(static_cast<int>(hidden_size));
  return (bytes + 255) / 256 * 256;
}

template <typename T>
void LaunchTyped(const Params& params, void* workspace, cudaStream_t stream) {
  uint8_t* quantized_rows = static_cast<uint8_t*>(workspace);
  Tile* tiles = reinterpret_cast<Tile*>(quantized_rows + QuantizedRowsBytes(params.num_rows, params.hidden_size));
  const int max_tiles = static_cast<int>(MaxTiles(params.num_rows * params.top_k, params.num_experts));

  LaunchWithPdl(QuantizeRowsNvfp4Kernel<T>, static_cast<unsigned>(params.num_rows), kThreads, 0, stream,
                static_cast<const T*>(params.input), quantized_rows, params.hidden_size);
  LaunchWithPdl(PlanTilesKernel, 1u, kThreads, (params.num_experts + 1) * sizeof(int), stream, params.expert_first_route,
                tiles, params.num_experts, max_tiles);
  const KernelArgs args{tiles,
                        quantized_rows,
                        params.fc1_weights,
                        params.fc1_scales,
                        params.fc1_global_scales,
                        params.fc2_weights,
                        params.fc2_scales,
                        params.fc2_global_scales,
                        params.permuted_row_to_unpermuted_row,
                        params.expert_output,
                        static_cast<int>(params.num_rows),
                        params.hidden_size,
                        params.inter_size};
  const int shared_bytes = SharedMemoryBytes(params.hidden_size, params.inter_size);
  CUDA_CALL_THROW(
      cudaFuncSetAttribute(ExpertTileKernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  LaunchWithPdl(ExpertTileKernel<T>, static_cast<unsigned>(max_tiles), kThreads, static_cast<size_t>(shared_bytes), stream,
                args);
}

}  // namespace

bool IsSupported(int sm, int64_t num_rows, int64_t hidden_size, int64_t inter_size, int64_t num_experts,
                 int64_t top_k) {
  constexpr int64_t kStagePairValues = 2 * kStageValues;  // block scales are loaded for two stages at a time
  constexpr int64_t kMaxRoutes = 1 << 24;
  return (sm == 120 || sm == 121) && num_rows > 0 && top_k > 0 && num_experts > 0 && num_experts <= 4096 &&
         num_rows <= kMaxRoutes / top_k && hidden_size > 0 && hidden_size <= 8192 && hidden_size % (4 * kStagePairValues) == 0 &&
         inter_size > 0 && inter_size <= 8192 && inter_size % kStagePairValues == 0 &&
         SharedMemoryBytes(static_cast<int>(hidden_size), static_cast<int>(inter_size)) <= kMaxSharedMemoryBytes;
}

size_t GetWorkspaceSize(int64_t num_rows, int64_t hidden_size, int64_t num_experts, int64_t top_k) {
  return QuantizedRowsBytes(num_rows, hidden_size) +
         static_cast<size_t>(MaxTiles(num_rows * top_k, num_experts)) * sizeof(Tile);
}

void Launch(const Params& params, void* workspace, cudaStream_t stream) {
  if (params.is_fp16) {
    LaunchTyped<half>(params, workspace, stream);
  } else {
    LaunchTyped<__nv_bfloat16>(params, workspace, stream);
  }
}

}  // namespace onnxruntime::llm::kernels::moe_nvfp4_prefill
