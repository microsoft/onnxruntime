/*
 * Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <utility>

#include <initializer_list>

namespace onnxruntime::llm {
namespace kernels {
namespace fpA_intB_gemv {

enum class KernelType {
  FP16Int8Groupwise,
  FP16Int4Groupwise,
  FP16Int2Groupwise,
  FP16Int8PerChannel,
  FP16Int4PerChannel,
  FP16Int2PerChannel,
  BF16Int8Groupwise,
  BF16Int4Groupwise,
  BF16Int2Groupwise,
  BF16Int8PerChannel,
  BF16Int4PerChannel,
  BF16Int2PerChannel
};

inline std::pair<int, int> GetInt4DecodeGeometry(int variant) {
  switch (variant) {
    case 2:
      return {2, 128};
    case 3:
      return {2, 256};
    case 4:
      return {4, 128};
    case 5:
      return {4, 256};
    case 6:
      return {8, 128};
    case 7:
      return {8, 256};
    default:
      return {0, 0};
  }
}

inline bool IsInt4DecodeGeometryLegal(int variant, int n, int k, int interleave) {
  const auto [tile, threads] = GetInt4DecodeGeometry(variant);
  return tile != 0 && threads != 0 && interleave == 4 && n >= 64 && n % 64 == 0 &&
         k >= 64 && k % 64 == 0 && n % (tile * interleave) == 0 && n / (tile * interleave) <= 65535;
}

// A device whose M = 8 tile windows were measured: SM 8.0 with 108 SMs (A100 40 GB / 80 GB, PCIe or SXM).
// The SM count separates it from the 56-SM A30, which is also SM 8.0.
inline bool IsA100Device(int device_sm, int device_sm_count) {
  return device_sm == 80 && device_sm_count == 108;
}

// SM 9.0 with 132 SMs: the H200 that the H200 M = 8 tile rule was measured on. H100 SXM, H800 and GH200
// report the same pair and therefore share the rule, but were not measured. The SM count separates the
// group from the 114-SM H100 PCIe and the 78-SM H20.
inline bool IsH200Device(int device_sm, int device_sm_count) {
  return device_sm == 90 && device_sm_count == 132;
}

// Devices with their own measured M = 8 tile rule; every other device keeps the device-independent cutoffs.
enum class M8GemvDevice {
  kUnmeasured,
  kA100,
  kH200,
};

inline M8GemvDevice GetM8GemvDevice(int device_sm, int device_sm_count) {
  if (IsA100Device(device_sm, device_sm_count)) {
    return M8GemvDevice::kA100;
  }
  return IsH200Device(device_sm, device_sm_count) ? M8GemvDevice::kH200 : M8GemvDevice::kUnmeasured;
}

// Bytes one INT4 launch streams: the packed weights plus one 16-bit scale per column and group.
inline int64_t Int4WeightAndScaleBytes(int n, int k, int group_size) {
  return static_cast<int64_t>(n) * k / 2 + static_cast<int64_t>(n) * (k / group_size) * 2;
}

// H200 INT4 rule (FP16 and BF16, group size 32 / 64 / 128). A narrow block (CtaN = 2) covers 8 columns and 5
// blocks are resident per SM (92 registers); a default block (CtaN = 4) covers 16 columns and 3 are resident
// (142 - 146 registers). The default tile therefore holds 6336 columns per wave and the narrow tile 5280
// (= 132 * 5 * 8).
//   * N <= 4224 (= 132 * 32): neither tile gives the busiest SM more than 32 columns, so mostly latency
//     differs. The narrow tile gains 2 - 5% on average while the weight stream is small and loses it (BF16
//     first) as the stream grows.
//   * 4224 < N <= 5280: the default tile leaves some SMs with 48 columns against 40 for the narrow tile, a
//     7 - 18% gain that fades as the stream grows and is gone at about 44 MB.
//   * N > 5280: the narrow tile needs a second wave and is 6 - 83% slower up to N = 6144. Further up (group size
//     32 only) it wins by at most 5% in scattered windows that the rule does not chase.
// A bias epilogue makes the narrow K loop 6 - 32% slower than the default one (the penalty grows with K). Only
// the wave gain of the 4224 < N <= 5280 window survives it, up to 34 MB.
// The fade follows the bytes of weights plus scales: group sizes 32, 64 and 128 collapse onto one curve in
// bytes but not in weight elements. The caps stay below the measured crossover; in the rotating-weights
// sweeps the shapes they select were at most 1.8% slower than the default tile.
inline bool IsH200Int4M8NarrowTile(int n, int k, int group_size, bool has_bias) {
  constexpr int kTieMaxN = 4224;
  constexpr int kOneWaveMaxN = 5280;
  constexpr int64_t kTieMaxBytes = 28'000'000;
  constexpr int64_t kOneWaveMaxBytes = 42'000'000;
  constexpr int64_t kBiasOneWaveMaxBytes = 34'000'000;
  if (n > kOneWaveMaxN || group_size <= 0) {
    return false;
  }
  const int64_t bytes = Int4WeightAndScaleBytes(n, k, group_size);
  if (has_bias) {
    return n > kTieMaxN && bytes <= kBiasOneWaveMaxBytes;
  }
  return bytes <= (n <= kTieMaxN ? kTieMaxBytes : kOneWaveMaxBytes);
}

// The A100 and H200 rules were timed with FP16 / BF16, group size 32 / 64 / 128, no zero points, activation
// scales or alpha-in-advance; the dispatcher keeps the default tile on those devices for anything else. A bias
// epilogue is decided here because the H200 rule has its own window for it. Every other device keeps the
// device-independent cutoffs.
inline int PickM8GemvCtaN(M8GemvDevice device, int m, int n, int k, int group_size, int interleave,
                          bool has_bias, int base_cta_n) {
  if (m != 8 || base_cta_n != 4 || (interleave != 2 && interleave != 4) ||
      n <= 0 || n % ((base_cta_n / 2) * interleave) != 0) {
    return base_cta_n;
  }
  bool narrow;
  switch (device) {
    case M8GemvDevice::kA100:
      // A100 timings need both lower and upper bounds: more blocks help only until the narrow tile crosses
      // a resident-block wave boundary. They were taken with the scale-only epilogue.
      narrow = !has_bias && (interleave == 4
                                 ? ((n > 3456 && n <= 4320) || (k <= 3072 && n > 1728 && n <= 2560))
                                 : (n > 864 && n <= 1304));
      break;
    case M8GemvDevice::kH200:
      // INT8 (interleave 2) never beat the default tile by a margin that survives K, with or without a bias:
      // the narrow tile slows down steadily with K and only small, non-monotonic windows remain.
      narrow = interleave == 4 && IsH200Int4M8NarrowTile(n, k, group_size, has_bias);
      break;
    default: {
      const int max_grid_y = interleave == 2 ? 160 : 320;
      narrow = n / (base_cta_n * interleave) <= max_grid_y;
      break;
    }
  }
  return narrow ? base_cta_n / 2 : base_cta_n;
}

// SM count that the wave-aware tile selection (PickGemvCtaN) runs with: the one the caller reports in
// Params::device_sm_count if the device is sm_12x (consumer / workstation Blackwell), else 0. A caller that does
// not report its device (0) gets 0 as well, so it never gets a wave-aware tile.
inline int GemvPickSmCount(int device_sm, int device_sm_count) {
  return device_sm / 10 == 12 && device_sm_count > 0 ? device_sm_count : 0;
}

// Picks the dense GEMV column tile (CtaN) that fills the GPU's block slots best.
//
// The M = 8 kernel is register-limited to 4 / 3 / 2 resident 128-thread blocks per SM for
// CtaN = 2 / 4 / 8 (fp16 int4 on sm_120: 110 / 140 / 250 registers), and a decode projection
// launches only n / (CtaN * interleave) blocks, so the last wave is often mostly empty (for
// example N = 10240 at CtaN = 4 runs 640 blocks on the 510 slots of an RTX 5090). Returns the
// candidate with the highest wave efficiency, and only leaves `base_cta_n` when the gain is clear.
// The slot counts and the gain were measured on sm_120 only, so `sm_count` (GemvPickSmCount) is 0 elsewhere.
inline int PickGemvCtaN(bool wave_aware, int m, int n, int interleave, int base_cta_n, int sm_count) {
  if (!wave_aware || m != 8 || sm_count <= 0) {
    return base_cta_n;
  }
  auto efficiency = [&](int cta_n, int blocks_per_sm) {
    int const cols = cta_n * interleave;
    if (n % cols != 0) {
      return 0.0;
    }
    long long const blocks = n / cols;
    long long const slots = static_cast<long long>(sm_count) * blocks_per_sm;
    long long const waves = (blocks + slots - 1) / slots;
    return static_cast<double>(blocks) / static_cast<double>(waves * slots);
  };
  auto blocks_per_sm = [](int cta_n) { return cta_n <= 2 ? 4 : (cta_n <= 4 ? 3 : 2); };
  int best = base_cta_n;
  double best_eff = efficiency(base_cta_n, blocks_per_sm(base_cta_n)) * 1.05;
  for (int cta_n : {base_cta_n / 2, base_cta_n * 2}) {
    double const eff = efficiency(cta_n, blocks_per_sm(cta_n));
    if (eff > best_eff) {
      best = cta_n;
      best_eff = eff;
    }
  }
  return best;
}

struct Params {
  using Pointer = void*;
  using ConstPointer = void const*;
  Pointer act;
  Pointer act_scale;
  Pointer weight;
  Pointer scales;
  Pointer zeros;
  Pointer bias;
  Pointer out;
  float alpha;
  int m;
  int n;
  int k;
  int groupsize;
  KernelType type;
  bool apply_alpha_in_advance;
  // Selects the paired-K fp16 int4 kernel (M = 5..8). Ignored when the kernel does not support it.
  bool paired_k = false;
  bool wave_aware = false;
  bool debug = false;
  // Allows the tensor-core kernels for BF16 activations with symmetric group-wise weights: INT8 at M = 1..8 on SM 8.9+
  // and group-32 INT4 at M = 2..16 on SM 9.x (device_sm and device_sm_count must be reported). Other launches ignore
  // it.
  bool tensor_core = false;
  int decode_variant = 0;
  // Device that runs the launch, reported by the caller (0 = unknown, which selects the device-independent
  // cutoffs and no wave-aware tile). The raw device values, not the packing arch passed to kernel_launcher. The
  // dispatcher keys its M = 8 tile choices (A100 windows, wave-aware SM count) on them instead of querying the
  // CUDA runtime on every launch.
  int device_sm = 0;        // major * 10 + minor
  int device_sm_count = 0;  // multiProcessorCount
  // Fused SwiGLU (MatMulNBits activation = "swiglu"): the n weight columns alternate blocks of 4 gate and 4 up columns,
  // and `out` is [m, n / 2] = SwiGLU(gate, up) of the activation-type-rounded gate and up values. Served by the scalar
  // GEMV and the BF16 INT4 tensor-core GEMV; the caller must not select another kernel.
  bool swiglu = false;
  // Whether `weight` and `scales` are constants, not written by an earlier kernel in the stream. Under programmatic
  // dependent launch the tensor-core GEMVs load them before waiting for the producer of the activations, so they use
  // a plain launch when this is false.
  bool constant_weights = true;
  // Whether the kernel may start while the previous kernel of the stream still runs (programmatic dependent launch), if
  // OverlapAvailable().
  bool programmatic_launch = true;
  // K steps of weights that the INT8 GEMV and the BF16 x INT4 short GEMM request for the L2 cache ahead of their loads
  // when they overlap the previous kernel.
  int prefetch_steps = 0;
  // INT4: -24 times every scale is finite and exact in the scales' type (Int4ScalesAreShort), so the tensor-core GEMV may
  // dequantize with one FMA. Up to six (BF16) or nine (FP16) significant bits are enough, except for FP16 scales above 2729.
  // The dequantized weights are the same either way.
  bool short_scales = false;
  // Set by the launch: whether the kernel was launched so that it may overlap the previous one.
  bool overlapped = false;

  Params(ConstPointer _act, ConstPointer _act_scale, ConstPointer _weight, ConstPointer _scales, ConstPointer _zeros,
         ConstPointer _bias, Pointer _out, float _alpha, int _m, int _n, int _k, int _groupsize, KernelType _type,
         bool _apply_alpha_in_advance = false)
      : act(const_cast<Pointer>(_act)),
        act_scale(const_cast<Pointer>(_act_scale)),
        weight(const_cast<Pointer>(_weight)),
        scales(const_cast<Pointer>(_scales)),
        zeros(const_cast<Pointer>(_zeros)),
        bias(const_cast<Pointer>(_bias)),
        out(_out),
        alpha(_alpha),
        m(_m),
        n(_n),
        k(_k),
        groupsize(_groupsize),
        type(_type),
        apply_alpha_in_advance(_apply_alpha_in_advance) {
  }

  // Whether a kernel may overlap the previous one although it loads weights and scales before it waits for that one.
  bool CanLoadWeightsEarly() const { return programmatic_launch && constant_weights; }
};

void kernel_launcher(int kernel_arch, Params& params, cudaStream_t s);

// Whether kernels can overlap the previous kernel of their stream on the current device: the device and the kernel images
// are SM 9.0 or newer, the driver accepts the launch attribute, and ORT_DENSE_PDL is not 0. The first call for a device
// launches an empty kernel, so it must not happen while a CUDA graph is captured.
bool OverlapAvailable();

bool is_supported(int device_arch, int kernel_arch, KernelType kernel_type);

// FP16/BF16 × symmetric INT4 with group size 32 and SM80-interleaved weights. The BF16 kernel overlaps the previous one
// only for up to 16 rows and if its blocks fit on the device at once.
bool LaunchFp16Int4ShortGemm(const Params& params, cudaStream_t stream, int max_m = 16);
bool LaunchBf16Int4ShortGemm(Params& params, cudaStream_t stream, int max_m = 16);
// BF16 / FP16 x symmetric INT4, group size 32, SM80-interleaved weights, 1..16 rows: tensor-core GEMV with deep load
// pipelining (see int4_tc_gemv.cuh). Returns false without launching for unsupported launches.
bool LaunchBf16Int4TcGemv(Params& params, cudaStream_t stream);
bool LaunchFp16Int4TcGemv(Params& params, cudaStream_t stream);
// Whether all `count` scales (device memory; BF16Int4Groupwise or FP16Int4Groupwise gives their type) qualify for
// Params::short_scales. `scratch` is one int of device memory. Synchronizes the stream.
cudaError_t Int4ScalesAreShort(const void* scales, KernelType type, int64_t count, int* scratch, cudaStream_t stream,
                               bool& result);
// 17..32 rows of a narrow projection on SM 9.0 (int4_tc_gemv.cuh); false without launching for any other launch.
bool LaunchBf16Int4TcGemvWide(Params& params, cudaStream_t stream);
bool LaunchBf16Int8ShortGemm(const Params& params, cudaStream_t stream);
// BF16 x symmetric INT8, SM80-interleaved weights, 1..8 rows: tensor-core GEMV (int8_tc_gemv.cuh) that overlaps the
// previous kernel of the stream. False without launching when it cannot do that here, and for unsupported launches.
bool LaunchBf16Int8TcGemvOverlapping(Params& params, cudaStream_t stream);
// BF16 x symmetric INT4 or INT8, SM80-interleaved constant weights, 1..8 rows and at most one block of 16 columns per
// SM, with programmatic dependent launch: K split over thread block clusters (cluster_tc_gemv.cuh). Bit-identical to
// the other tensor-core kernels. False without launching for any other launch.
bool LaunchBf16ClusterGemv(const Params& params, cudaStream_t stream);

// Dequantizes symmetric INT8 weights in the SM80-interleaved layout that kernel_launcher reads for packing arch 80
// into a row-major [n, k] matrix of the activation type of `type` (an FP16/BF16 Int8Groupwise kernel type).
// `scales` is [k / group_size, n] and the weights are value + 128. Returns false without launching when the shape or
// the pointers are unsupported: n % 16, k % 64, a group size that is not a power of two >= 16 dividing k, an
// unaligned weight/scale/output pointer, or n * k / 32 >= 2^31.
bool dequantize_int8_interleaved(KernelType type, const void* weight, const void* scales, void* out, int n, int k,
                                 int group_size, cudaStream_t stream);

// INT4 counterpart of dequantize_int8_interleaved for the SM80 interleaved layout, over a slice of n_cols columns
// (a multiple of dequantize_int4_slice_columns()) whose weights and scales start at the given pointers; scales keep
// the full matrix's row stride scale_stride. Returns false when the arguments are unsupported.
bool dequantize_int4_interleaved(KernelType type, const void* weight, const void* scales, void* out, int n_cols,
                                 int k, int group_size, int scale_stride, cudaStream_t stream);
int dequantize_int4_slice_columns();

// FP8 prefill operands (fp8_prefill.cuh). dequantize_int4_interleaved_to_fp8 writes a slice like
// dequantize_int4_interleaved, as FP8 E4M3 bytes of weight / col_scales[c], where col_scales[c] (and
// col_inv_scales[c] = 1 / col_scales[c]) is the power of two that brings the column's largest possible |weight| into
// the E4M3 range.
// int4_column_scales_to_fp8 computes only these scales, from scales [k / group_size, scale_stride].
// quantize_rows_to_fp8 writes each row of a (the activation type of `type`) as E4M3 bytes of value / a_scales[r], with
// a power-of-two a_scales[r] set by the row's largest |value|. All return false when the arguments are unsupported.
bool int4_column_scales_to_fp8(KernelType type, const void* scales, float* col_scales, float* col_inv_scales,
                               int n_cols, int k, int group_size, int scale_stride, cudaStream_t stream);
bool dequantize_int4_interleaved_to_fp8(KernelType type, const void* weight, const void* scales, uint8_t* out,
                                        float* col_scales, float* col_inv_scales, int n_cols, int k, int group_size,
                                        int scale_stride, cudaStream_t stream);
bool quantize_rows_to_fp8(KernelType type, const void* a, uint8_t* a8, float* a_scales, int m, int k,
                          cudaStream_t stream);

bool dequantize_int8_interleaved_to_row_int8(KernelType type, const void* weight, const void* scales,
                                             int8_t* w_i8, float* w_scales, int n, int k, int group_size,
                                             cudaStream_t stream);
bool quantize_rows_to_int8(KernelType type, const void* a, int8_t* a_i8, float* a_scales, int m, int k,
                           cudaStream_t stream);
bool dequantize_int32_gemm_output(KernelType type, const int32_t* c_i32, const float* a_scales,
                                  const float* w_scales, const void* a, const void* weight, const void* scales,
                                  void* out, int m, int n, int k, int group_size, cudaStream_t stream);

}  // namespace fpA_intB_gemv
}  // namespace kernels
}  // namespace onnxruntime::llm
