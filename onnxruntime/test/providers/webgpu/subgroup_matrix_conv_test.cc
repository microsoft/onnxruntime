// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/nn/subgroup_matrix_conv.h"
#include "core/providers/webgpu/vendor/intel/intel_device_info.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup_utils.h"
#include "core/providers/webgpu/vendor/intel/math/subgroup_matrix_tiling_selector.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "test/providers/provider_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "default_providers.h"

namespace onnxruntime {
namespace test {

// Reference NCHW 2D convolution (group == 1).
static void ComputeExpectedConv(const std::vector<float>& x, const std::vector<float>& w,
                                const std::vector<float>& b, std::vector<float>& y,
                                int64_t N, int64_t Cin, int64_t H, int64_t W,
                                int64_t Cout, int64_t kh, int64_t kw,
                                int64_t stride_h, int64_t stride_w,
                                int64_t pad_h, int64_t pad_w,
                                int64_t dil_h, int64_t dil_w,
                                int64_t out_h, int64_t out_w) {
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t co = 0; co < Cout; ++co) {
      for (int64_t oh = 0; oh < out_h; ++oh) {
        for (int64_t ow = 0; ow < out_w; ++ow) {
          float sum = b.empty() ? 0.0f : b[co];
          for (int64_t ci = 0; ci < Cin; ++ci) {
            for (int64_t r = 0; r < kh; ++r) {
              for (int64_t s = 0; s < kw; ++s) {
                const int64_t ih = oh * stride_h - pad_h + r * dil_h;
                const int64_t iw = ow * stride_w - pad_w + s * dil_w;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                  continue;
                }
                const float xv = x[((n * Cin + ci) * H + ih) * W + iw];
                const float wv = w[((co * Cin + ci) * kh + r) * kw + s];
                sum += xv * wv;
              }
            }
          }
          y[((n * Cout + co) * out_h + oh) * out_w + ow] = sum;
        }
      }
    }
  }
}

#if !defined(DISABLE_CONTRIB_OPS)
// Reference for the fused activations; must stay in step with GetActivationSnippet
// (core/providers/webgpu/nn/fuse_utils.cc), which the kernel's epilogue builds from.
static void ApplyExpectedActivation(const std::string& kind, const std::vector<float>& params,
                                    std::vector<float>& y) {
  const float alpha = params.size() > 0 ? params[0] : 0.0f;
  const float beta = params.size() > 1 ? params[1] : 0.0f;
  for (float& v : y) {
    if (kind == "Relu") {
      v = std::max(v, 0.0f);
    } else if (kind == "Sigmoid") {
      v = 1.0f / (1.0f + std::exp(-v));
    } else if (kind == "Clip") {
      v = std::clamp(v, alpha, beta);
    } else if (kind == "HardSigmoid") {
      v = std::clamp(alpha * v + beta, 0.0f, 1.0f);
    } else if (kind == "LeakyRelu") {
      v = v >= 0.0f ? v : alpha * v;
    } else if (kind == "Tanh") {
      v = std::tanh(v);
    } else if (kind == "QuickGelu") {
      v = v * (1.0f / (1.0f + std::exp(-(alpha * v))));
    } else if (kind == "HardSwish") {
      v = v * std::clamp(v * (1.0f / 6.0f) + 0.5f, 0.0f, 1.0f);
    } else if (kind == "Elu") {
      v = v >= 0.0f ? v : alpha * (std::exp(v) - 1.0f);
    } else if (kind == "ThresholdedRelu") {
      v = v > alpha ? v : 0.0f;
    } else if (kind == "Erf") {
      v = std::erf(v);
    } else if (kind == "Gelu") {
      v = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f));
    } else if (kind == "FastGelu") {
      v = v * (0.5f + 0.5f * std::tanh(v * (0.035677408136300125f * v * v + 0.79788456080286535f)));
    } else if (kind == "Softplus") {
      v = std::max(v, 0.0f) + std::log(1.0f + std::exp(-std::abs(v)));
    } else {
      FAIL() << "unhandled activation in the test reference: " << kind;
    }
  }
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

// Runs a Conv over the WebGPU EP and compares against the CPU reference above. A
// non-empty `activation` switches to FusedConv instead.
//
// Device-independent by construction (enabled, not DISABLED_ like the *_large tests
// here): where CanApplySubgroupMatrixConv() declines, the EP falls back to regular
// conv, which must match the same reference -- so a failure is a real defect
// either way, not a capability gap.
//
// `quantize_inputs` snaps X, W and B to {-0.5, 0, 0.5}, so every conv output is a
// multiple of 0.25; f16 holds those exactly up to 512 (far beyond 0.25 * K + 0.5
// for the shapes here), so outputs are exact even with f16 accumulation. Needed by discontinuous activations, where a
// rounding difference right at the threshold would otherwise flip the output.
static void RunConvTest(int64_t N, int64_t Cin, int64_t H, int64_t W,
                        int64_t Cout, int64_t kh, int64_t kw,
                        int64_t stride = 1, int64_t pad = 0, int64_t dilation = 1,
                        bool has_bias = false,
                        const std::string& activation = "",
                        const std::vector<float>& activation_params = {},
                        float abs_err = 0.06f, float rel_err = 0.02f,
                        bool weight_is_initializer = true,
                        const std::string& auto_pad = "NOTSET",
                        bool quantize_inputs = false) {
#if defined(DISABLE_CONTRIB_OPS)
  if (!activation.empty()) {
    GTEST_SKIP() << "FusedConv requires contrib ops.";
  }
#endif
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  const int64_t out_h = (H + 2 * pad - dilation * (kh - 1) - 1) / stride + 1;
  const int64_t out_w = (W + 2 * pad - dilation * (kw - 1) - 1) / stride + 1;
  ASSERT_GT(out_h, 0);
  ASSERT_GT(out_w, 0);

  const std::vector<int64_t> x_dims{N, Cin, H, W};
  const std::vector<int64_t> w_dims{Cout, Cin, kh, kw};
  const std::vector<int64_t> b_dims{Cout};
  const std::vector<int64_t> y_dims{N, Cout, out_h, out_w};

  RandomValueGenerator random{1234};
  std::vector<float> x_vals(random.Gaussian<float>(AsSpan(x_dims), 0.0f, 0.25f));
  std::vector<float> w_vals(random.Gaussian<float>(AsSpan(w_dims), 0.0f, 0.25f));
  std::vector<float> b_vals = has_bias ? random.Gaussian<float>(AsSpan(b_dims), 0.0f, 0.25f)
                                       : std::vector<float>{};
  if (quantize_inputs) {
    auto quantize = [](std::vector<float>& values) {
      for (float& v : values) {
        v = 0.5f * std::clamp(std::round(v / 0.25f), -1.0f, 1.0f);
      }
    };
    quantize(x_vals);
    quantize(w_vals);
    quantize(b_vals);
  }

  std::vector<float> expected(static_cast<size_t>(N * Cout * out_h * out_w));
  ComputeExpectedConv(x_vals, w_vals, b_vals, expected, N, Cin, H, W, Cout, kh, kw,
                      stride, stride, pad, pad, dilation, dilation, out_h, out_w);

  std::unique_ptr<OpTester> test;
  if (activation.empty()) {
    test = std::make_unique<OpTester>("Conv", 11);
  } else {
#if !defined(DISABLE_CONTRIB_OPS)
    test = std::make_unique<OpTester>("FusedConv", 1, onnxruntime::kMSDomain);
    test->AddAttribute("activation", activation);
    // GetFusedActivationAttr requires the attribute for the parameterized kinds and
    // ignores it for the rest, so only set it when the case supplies parameters.
    if (!activation_params.empty()) {
      test->AddAttribute("activation_params", activation_params);
    }
    ApplyExpectedActivation(activation, activation_params, expected);
#endif
  }
  test->AddAttribute("group", static_cast<int64_t>(1));
  test->AddAttribute("kernel_shape", std::vector<int64_t>{kh, kw});
  if (auto_pad == "NOTSET") {
    test->AddAttribute("pads", std::vector<int64_t>{pad, pad, pad, pad});
  } else {
    // auto_pad and pads are mutually exclusive; pick pad/N/H/W to match (e.g. VALID
    // with pad == 0).
    test->AddAttribute("auto_pad", auto_pad);
  }
  test->AddAttribute("strides", std::vector<int64_t>{stride, stride});
  test->AddAttribute("dilations", std::vector<int64_t>{dilation, dilation});

  test->AddInput<MLFloat16>("X", x_dims, FloatsToMLFloat16s(x_vals));
  // Default (constant) weight exercises the cached-transpose branch; RuntimeWeight
  // covers the non-constant (rebuilt every run) one.
  test->AddInput<MLFloat16>("W", w_dims, FloatsToMLFloat16s(w_vals), weight_is_initializer);
  if (has_bias) {
    test->AddInput<MLFloat16>("B", b_dims, FloatsToMLFloat16s(b_vals));
  }
  test->AddOutput<MLFloat16>("Y", y_dims, FloatsToMLFloat16s(expected));
  test->SetOutputAbsErr("Y", abs_err);
  test->SetOutputRelErr("Y", rel_err);

  test->ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

// K = kh*kw*Cin is a multiple of 16: the aligned fast path. out_h*out_w and Cout are
// tile multiples here (no partial tiles).
TEST(SubgroupMatrixConv, Aligned) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/16, /*W=*/16, /*Cout=*/64, /*kh=*/3, /*kw=*/3);
  RunConvTest(/*N=*/1, /*Cin=*/32, /*H=*/8, /*W=*/8, /*Cout=*/128, /*kh=*/3, /*kw=*/3);
}

// Partial output tiles: out_h*out_w (M) and/or Cout (N) are not tile multiples,
// exercising the kernel's bounds-checked M stores and its N tile shift.
TEST(SubgroupMatrixConv, PartialTiles) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/15, /*W=*/13, /*Cout=*/66, /*kh=*/3, /*kw=*/3);
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/17, /*W=*/9, /*Cout=*/130, /*kh=*/3, /*kw=*/3);
}

// Cout (GEMM N) values that stress the trailing-N-tile shift keeping the unchecked
// weight load inside the buffer. tile_n clamps to the largest multiple of 16 in
// Cout, so Cout in (16, 32) overlaps the shifted tile with the previous one by all
// but (Cout - 16) columns -- n_skip near kTileN, the narrowest write-out this
// kernel does.
//
//   16  -> exactly one N block, num_n_tile == 1, no shift at all
//   17  -> odd, minimal overhang: last tile shifts back by 15, writes 1 column
//   18  -> n_skip == 14, writes 2 columns
//   31  -> odd, largest overhang below the next block
//   33  -> odd, just past two blocks
//   50  -> if the selector picks tile_n 64 the clamp cuts it to 48, i.e. three
//          subgroup matrices along N, a count the candidate list never produces
//          on its own
//
// Odd values also cover the removal of the old N % 2 == 0 restriction: unlike the
// MatMul kernel, this one needs no even N because its weight is column-major with
// stride K, so load alignment follows from K % 16 == 0 rather than from Cout.
TEST(SubgroupMatrixConv, ShiftedAndOddNTiles) {
  for (int64_t channels_out : {16, 17, 18, 31, 33, 50}) {
    RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/10, /*W=*/10, /*Cout=*/channels_out, /*kh=*/3, /*kw=*/3);
  }
  // Odd Cout together with a bias, which the epilogue indexes by the shifted column.
  RunConvTest(/*N=*/2, /*Cin=*/16, /*H=*/11, /*W=*/7, /*Cout=*/17, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true);
}

// Cin values that select each im2col gather width (vec_size 4 / 2 / 1). K must stay a
// multiple of 16, so the kernel size is chosen per case to make kh*kw*Cin align.
TEST(SubgroupMatrixConv, GatherVectorWidths) {
  // Cin % 4 == 0 -> vec_size 4.
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3);
  // Cin % 4 != 0, Cin % 2 == 0 -> vec_size 2. K = 2*4*6 = 48.
  RunConvTest(/*N=*/1, /*Cin=*/6, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/2, /*kw=*/4);
  // Cin odd -> vec_size 1. K = 2*8*3 = 48.
  RunConvTest(/*N=*/1, /*Cin=*/3, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/2, /*kw=*/8);
}

namespace {

// One Conv of the large-output suites below.
struct LargeConvCase {
  const char* what;
  int64_t N, Cin, H, W, Cout, kh, kw, stride, pad, dilation;
  bool has_bias;
  const char* activation;  // "" for a plain Conv; any other value runs FusedConv (contrib ops)
  bool weight_is_initializer;
  bool hwio;  // the weight reaches the kernel prepacked as HWIO (FusedConv, see SharedPrepackHWIO)
};

// The implicit GEMM the kernel sees: M = out_h * out_w, N = Cout, K = kh * kw * Cin.
struct GemmShape {
  uint32_t M, N, K, batch;
};

GemmShape GemmShapeOf(const LargeConvCase& c) {
  const int64_t out_h = (c.H + 2 * c.pad - c.dilation * (c.kh - 1) - 1) / c.stride + 1;
  const int64_t out_w = (c.W + 2 * c.pad - c.dilation * (c.kw - 1) - 1) / c.stride + 1;
  return {static_cast<uint32_t>(out_h * out_w), static_cast<uint32_t>(c.Cout),
          static_cast<uint32_t>(c.kh * c.kw * c.Cin), static_cast<uint32_t>(c.N)};
}

// Mirrors the operand alignment SubgroupMatrixConvImpl::Compute requires for the staged
// mode: Cin for the vec4 im2col gather, and Cout for an HWIO weight's vec4 copy.
bool StagedOperandsAligned(const LargeConvCase& c) {
  return c.Cin % 4 == 0 && (!c.hwio || c.Cout % 4 == 0);
}

void RunLargeConvCase(const LargeConvCase& c) {
  SCOPED_TRACE(c.what);
  RunConvTest(c.N, c.Cin, c.H, c.W, c.Cout, c.kh, c.kw, c.stride, c.pad, c.dilation, c.has_bias,
              c.activation, /*activation_params=*/{}, /*abs_err=*/0.06f, /*rel_err=*/0.02f,
              c.weight_is_initializer);
}

#if !defined(DISABLE_CONTRIB_OPS)
// Activation of the HWIO cases. The weight stays HWIO only when Im2ColMatMul does not take the
// Conv (PrePackInternal packs OHWI otherwise), and that depends on the fused activation, see
// IsActivationSupported in nn/im2col_matmul.cc. Keep this one Im2ColMatMul does not fuse, or
// the HWIO cases silently run with an OHWI weight.
constexpr const char* kHwioActivation = "Softplus";
#endif

// Shapes the Xe3-LPG selector gives the shared-memory staged tiling: at least 48 output
// rows, outputs of at least 24 tiles of 128x64 (384 hardware subgroups / 16 per workgroup),
// K a multiple of 16 and at least 64, Cin % 4 == 0 and, for HWIO, Cout % 4 == 0.
std::vector<LargeConvCase> StagedConvCases() {
  std::vector<LargeConvCase> cases = {
      {"full tiles", 1, 16, 64, 64, 64, 3, 3, 1, 1, 1, false, "", true, false},
      // Partial M and N tiles (zero-filled staging, bounds-checked write-out) with a bias.
      {"partial M and N tiles, bias", 1, 32, 61, 59, 70, 3, 3, 1, 1, 1, true, "", true, false},
      // Cin % 16 != 0: a 32 deep K slice spans several taps. Stride 2.
      {"K slice spans taps, stride 2", 1, 20, 129, 127, 64, 2, 2, 2, 0, 1, false, "", true, false},
      // Dilation and batch > 1, with N smaller than the tile.
      {"dilation, batch 2, N < tile", 2, 16, 48, 48, 32, 3, 3, 1, 2, 2, false, "", true, false},
      // Non-constant weight (transposed to OHWI every run).
      {"non-constant weight", 1, 16, 64, 64, 64, 3, 3, 1, 1, 1, false, "", false, false},
  };
#if !defined(DISABLE_CONTRIB_OPS)
  // HWIO weight, with a partial N tile and a bias.
  cases.push_back({"HWIO weight, partial N tile, bias", 1, 16, 64, 64, 68, 3, 3, 1, 1, 1, true, kHwioActivation, true, true});
#endif
  return cases;
}

// Large outputs that must stay on the direct tiling, each missing one staged requirement.
std::vector<LargeConvCase> DirectOnlyConvCases() {
  std::vector<LargeConvCase> cases = {
      // Cin % 4 != 0 (vec2 gather): the staged gather needs vec4 along cin. K = 80.
      {"Cin % 4 != 0", 1, 10, 130, 130, 64, 2, 4, 1, 0, 1, false, "", true, false},
      // K = 48 < 64: most of each 32 deep slice would be zero fill.
      {"K < 64", 1, 12, 130, 130, 64, 2, 2, 1, 0, 1, false, "", true, false},
  };
#if !defined(DISABLE_CONTRIB_OPS)
  // HWIO with Cout % 4 != 0: the staged weight copy is vec4 along N.
  cases.push_back({"HWIO, Cout % 4 != 0", 1, 16, 64, 64, 66, 3, 3, 1, 1, 1, true, kHwioActivation, true, true});
#endif
  return cases;
}

}  // namespace

// Device independent: the staged shapes and the shapes that must stay on the direct tiling
// both have to match the reference. Where the staged tiling is unavailable (any device but
// Xe3-LPG) this only exercises the fallback; StagedPath below is what requires the staged
// shader to run.
TEST(SubgroupMatrixConv, LargeOutputsMatchReference) {
  for (const auto& c : StagedConvCases()) {
    RunLargeConvCase(c);
  }
  for (const auto& c : DirectOnlyConvCases()) {
    RunLargeConvCase(c);
  }
}

// Device independent: which problems get the staged tiling, and what it needs from the device.
TEST(SubgroupMatrixConvStagedTiling, SelectedForStagedShapesOnXe3Lpg) {
  for (const auto& c : StagedConvCases()) {
    SCOPED_TRACE(c.what);
    ASSERT_TRUE(StagedOperandsAligned(c));
    const GemmShape g = GemmShapeOf(c);
    const auto tiling =
        webgpu::intel::SelectConvStagedTiling(webgpu::intel::gpu_arch::kXe3Lpg, g.M, g.N, g.K, g.batch);
    ASSERT_TRUE(tiling.has_value());
    EXPECT_EQ(tiling->tile_m, 128u);
    EXPECT_EQ(tiling->tile_n, 64u);
    EXPECT_EQ(tiling->split_k, 1u);
    EXPECT_EQ(tiling->sg_grid_m, 8u);
    EXPECT_EQ(tiling->sg_grid_n, 2u);
    EXPECT_EQ(tiling->tile_k, 32u);
    // A device at the WebGPU limits the kernel needs (512 invocations, 16 KB) takes it.
    wgpu::Limits limits{};
    limits.maxComputeInvocationsPerWorkgroup = 512;
    limits.maxComputeWorkgroupSizeX = 512;
    limits.maxComputeWorkgroupStorageSize = 16384;
    EXPECT_TRUE(webgpu::IsConvStagedTilingSupported(limits, *tiling, c.hwio));
  }
}

TEST(SubgroupMatrixConvStagedTiling, LeftToDirectTilingOtherwise) {
  using namespace webgpu::intel;
  for (const auto& c : DirectOnlyConvCases()) {
    SCOPED_TRACE(c.what);
    const GemmShape g = GemmShapeOf(c);
    // Either the selector declines, or Compute() does for the operand alignment.
    const bool selected = SelectConvStagedTiling(gpu_arch::kXe3Lpg, g.M, g.N, g.K, g.batch).has_value();
    EXPECT_FALSE(selected && StagedOperandsAligned(c));
  }

  constexpr auto kXe3Lpg = gpu_arch::kXe3Lpg;
  // Other architectures keep the direct tiling.
  EXPECT_FALSE(SelectConvStagedTiling(gpu_arch::kXeLpg, 4096, 64, 144, 1).has_value());
  EXPECT_FALSE(SelectConvStagedTiling("xe-2lpg", 4096, 64, 144, 1).has_value());
  EXPECT_FALSE(SelectConvStagedTiling("", 4096, 64, 144, 1).has_value());
  // K < 64, and K not a multiple of the 16 deep subgroup-matrix block.
  EXPECT_FALSE(SelectConvStagedTiling(kXe3Lpg, 16384, 64, 48, 1).has_value());
  EXPECT_FALSE(SelectConvStagedTiling(kXe3Lpg, 16384, 64, 72, 1).has_value());
  EXPECT_TRUE(SelectConvStagedTiling(kXe3Lpg, 16384, 64, 64, 1).has_value());
  // The 128x64 tile grid has to fill the hardware's subgroups; batch counts toward it.
  constexpr uint32_t kSubgroupsPerTile = 16;
  const uint32_t min_tiles = (HwSubgroups(kXe3Lpg) + kSubgroupsPerTile - 1) / kSubgroupsPerTile;
  EXPECT_TRUE(SelectConvStagedTiling(kXe3Lpg, min_tiles * 128, 64, 144, 1).has_value());
  EXPECT_FALSE(SelectConvStagedTiling(kXe3Lpg, (min_tiles - 1) * 128, 64, 144, 1).has_value());
  EXPECT_TRUE(SelectConvStagedTiling(kXe3Lpg, (min_tiles / 2) * 128, 64, 144, 2).has_value());

  // Fewer than 48 rows per image stay direct even when N or batch fills the GPU: the 128 row M
  // tile would be mostly zero padding and split-K lost. Every other gate passes in these shapes.
  EXPECT_TRUE(SelectConvStagedTiling(kXe3Lpg, 48, min_tiles * 64, 144, 1).has_value());
  EXPECT_FALSE(SelectConvStagedTiling(kXe3Lpg, 47, min_tiles * 64, 144, 1).has_value());
  EXPECT_TRUE(SelectConvStagedTiling(kXe3Lpg, 48, 64, 64, min_tiles).has_value());
  EXPECT_FALSE(SelectConvStagedTiling(kXe3Lpg, 1, 64, 64, min_tiles).has_value());  // 1x1 Conv, large batch
}

TEST(SubgroupMatrixConvGenericTiling, ShapeAndStorageBudgetBoundaries) {
  auto limits = [](uint32_t storage_bytes = 32768, uint32_t invocations = 1024,
                   uint32_t size_x = 1024) {
    wgpu::Limits l{};
    l.maxComputeWorkgroupStorageSize = storage_bytes;
    l.maxComputeInvocationsPerWorkgroup = invocations;
    l.maxComputeWorkgroupSizeX = size_x;
    return l;
  };
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  const webgpu::SubgroupMatrixConfig config8{kF16, kF16, 8, 16, 16, 32, false};
  const webgpu::SubgroupMatrixConfig config16{kF16, kF16, 16, 16, 16, 32, false};
  webgpu::SubgroupMatrixTiling t{};
  // Eligibility boundaries.
  EXPECT_FALSE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(), config8, 32, 0, t));   // K == 0
  EXPECT_FALSE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(), config8, 32, 24, t));  // K % 16 != 0
  EXPECT_FALSE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(), config8, 12, 32, t));  // N < 16
  // Tile-N is the largest of 16/32/64 fitting an aligned N.
  const std::pair<uint32_t, uint32_t> tile_n_cases[] = {
      {16, 16}, {24, 16}, {32, 32}, {33, 32}, {47, 32}, {48, 32}, {63, 32}, {64, 64}, {100, 64}};
  for (const auto& [n, expected_tile_n] : tile_n_cases) {
    SCOPED_TRACE(n);
    ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(), config8, n, 16, t));
    EXPECT_EQ(t.tile_m, 8u);
    EXPECT_EQ(t.tile_n, expected_tile_n);
    EXPECT_EQ(t.split_k, 1u);  // K=16 has a single K block
  }
  // 16x16x16 uses the larger subgroup-matrix M as its row tile.
  for (const auto& [n, expected_tile_n] : tile_n_cases) {
    SCOPED_TRACE(n);
    ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(), config16, n, 16, t));
    EXPECT_EQ(t.tile_m, 16u);
    EXPECT_EQ(t.tile_n, expected_tile_n);
    EXPECT_EQ(t.split_k, 1u);
  }
  // With enough K blocks and a 32 KB budget, split-K grows to 8.
  ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(), config8, 64, 256, t));
  EXPECT_EQ(t.split_k, 8u);
  // A budget that fits split-K=2 (2 * 8 * (64 + 16) * 2 bytes = 2560) but not more.
  ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(2560), config8, 64, 256, t));
  EXPECT_EQ(t.split_k, 2u);
  ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(2559), config8, 64, 256, t));
  EXPECT_EQ(t.split_k, 1u);
  // K=32 only has 2 K blocks, so split-K cannot exceed 1 (needs >= 2 blocks per split).
  ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(), config8, 64, 32, t));
  EXPECT_EQ(t.split_k, 1u);
  // Even split_k=1 needs its workgroup storage and 32 threads to fit.
  EXPECT_FALSE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(1279), config8, 64, 256, t));
  EXPECT_FALSE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(32768, 31), config8, 64, 256, t));
  // A size-X limit that fits one subgroup but not split-K=2 caps split_k at 1.
  ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(32768, 1024, 63), config8, 64, 256, t));
  EXPECT_EQ(t.split_k, 1u);
  // 16x16x16 needs more scratch per split: base is 16 * (64 + 16) * 2 = 2560 bytes.
  EXPECT_FALSE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(2559), config16, 64, 256, t));
  ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(2560), config16, 64, 256, t));
  EXPECT_EQ(t.split_k, 1u);
  ASSERT_TRUE(webgpu::SelectGenericSubgroupMatrixConvTiling(limits(5120), config16, 64, 256, t));
  EXPECT_EQ(t.split_k, 2u);
}

TEST(SubgroupMatrixConvGenericTiling, CapabilityEligibilityIsVendorNeutral) {
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  const std::array<wgpu::SubgroupMatrixConfig, 1> configs{{{kF16, kF16, 8, 16, 16, 32, 32}}};
  auto caps = [&](std::string_view vendor) {
    webgpu::SubgroupMatrixConvCapabilities c;
    c.vendor = vendor;
    c.subgroup_min_size = 16;
    c.subgroup_max_size = 32;
    c.has_subgroup_matrix_feature = true;
    c.has_subgroup_size_control = true;
    c.configs = configs;
    return c;
  };
  // Any adapter exposing the 8x16x16 F16 config qualifies; restoring a vendor gate
  // (e.g. vendor == "intel") fails these cases.
  for (std::string_view vendor : {"intel", "nvidia", "amd", "apple", "qualcomm", ""}) {
    SCOPED_TRACE(vendor);
    EXPECT_TRUE(webgpu::HasSubgroupMatrixConvSupport(caps(vendor)));
  }
  auto missing_feature = caps("amd");
  missing_feature.has_subgroup_matrix_feature = false;
  EXPECT_FALSE(webgpu::HasSubgroupMatrixConvSupport(missing_feature));
  auto missing_control = caps("amd");
  missing_control.has_subgroup_size_control = false;
  EXPECT_FALSE(webgpu::HasSubgroupMatrixConvSupport(missing_control));
  auto fixed_size = caps("nvidia");
  fixed_size.subgroup_min_size = 32;
  fixed_size.subgroup_max_size = 32;
  fixed_size.has_subgroup_size_control = false;
  EXPECT_TRUE(webgpu::HasSubgroupMatrixConvSupport(fixed_size));
  auto bad_range = caps("amd");
  bad_range.subgroup_min_size = 16;
  bad_range.subgroup_max_size = 16;
  EXPECT_FALSE(webgpu::HasSubgroupMatrixConvSupport(bad_range));
  const std::array<wgpu::SubgroupMatrixConfig, 1> other_config{{{kF16, kF16, 8, 8, 8, 32, 32}}};
  auto wrong_config = caps("amd");
  wrong_config.configs = other_config;
  EXPECT_FALSE(webgpu::HasSubgroupMatrixConvSupport(wrong_config));
  // NVIDIA Ampere+/Blackwell and AMD RDNA3+ expose 16x16x16 rather than 8x16x16.
  const std::array<wgpu::SubgroupMatrixConfig, 1> configs16{{{kF16, kF16, 16, 16, 16, 32, 32}}};
  auto nvidia16 = caps("nvidia");
  nvidia16.configs = configs16;
  EXPECT_TRUE(webgpu::HasSubgroupMatrixConvSupport(nvidia16));
  auto amd16 = caps("amd");
  amd16.configs = configs16;
  amd16.subgroup_min_size = 32;
  amd16.subgroup_max_size = 32;
  amd16.has_subgroup_size_control = false;
  EXPECT_TRUE(webgpu::HasSubgroupMatrixConvSupport(amd16));
}

TEST(SubgroupMatrixConvStagedTiling, DeviceLimitGate) {
  const webgpu::SubgroupMatrixTiling staged{128, 64, /*split_k=*/1, /*sg_grid_m=*/8, /*sg_grid_n=*/2, /*tile_k=*/32};
  auto limits = [](uint32_t invocations, uint32_t size_x, uint32_t storage_bytes) {
    wgpu::Limits l{};
    l.maxComputeInvocationsPerWorkgroup = invocations;
    l.maxComputeWorkgroupSizeX = size_x;
    l.maxComputeWorkgroupStorageSize = storage_bytes;
    return l;
  };
  for (const bool hwio : {false, true}) {
    SCOPED_TRACE(hwio ? "HWIO" : "OHWI");
    // 512 invocations; the f16 output tile (128 x 64 x 2 bytes = 16 KB) outsizes the A and B slices.
    EXPECT_TRUE(webgpu::IsConvStagedTilingSupported(limits(512, 512, 16384), staged, hwio));
    EXPECT_TRUE(webgpu::IsConvStagedTilingSupported(limits(1024, 1024, 65536), staged, hwio));
    // The WebGPU default workgroup size limit (256) and one byte too little shared memory.
    EXPECT_FALSE(webgpu::IsConvStagedTilingSupported(limits(256, 256, 65536), staged, hwio));
    EXPECT_FALSE(webgpu::IsConvStagedTilingSupported(limits(512, 256, 65536), staged, hwio));
    EXPECT_FALSE(webgpu::IsConvStagedTilingSupported(limits(1024, 1024, 16383), staged, hwio));
  }

  // Tilings the shader cannot express are declined whatever the device offers.
  const wgpu::Limits roomy = limits(1024, 1024, 65536);
  auto supported = [&](auto&& mutate) {
    webgpu::SubgroupMatrixTiling t = staged;
    mutate(t);
    return webgpu::IsConvStagedTilingSupported(roomy, t, /*b_is_hwio=*/false);
  };
  EXPECT_TRUE(supported([](auto&) {}));
  EXPECT_FALSE(supported([](auto& t) { t.split_k = 2; }));
  EXPECT_FALSE(supported([](auto& t) { t.tile_k = 0; }));
  EXPECT_FALSE(supported([](auto& t) { t.tile_k = 24; }));   // not a multiple of the 16 deep block
  EXPECT_FALSE(supported([](auto& t) { t.tile_k = 48; }));   // 512 threads cannot split 12 vec4 columns evenly
  EXPECT_FALSE(supported([](auto& t) { t.tile_m = 256; }));  // 4 subgroup matrices per subgroup along M
  EXPECT_FALSE(supported([](auto& t) { t.tile_n = 128; }));  // 4 along N
  EXPECT_FALSE(supported([](auto& t) { t.sg_grid_m = 0; }));
  EXPECT_FALSE(supported([](auto& t) { t.sg_grid_n = 0; }));
  EXPECT_FALSE(supported([](auto& t) { t.tile_m = 0; }));  // 0 is a multiple of the cell, spans 0 matrices
  EXPECT_FALSE(supported([](auto& t) { t.tile_n = 0; }));
}

namespace {

// The adapter facts the staged tiling keys on.
struct StagedConvDevice {
  std::string architecture;
  wgpu::Limits limits;
};

// The device StagedPath runs on, or why the staged shader cannot run here.
std::optional<StagedConvDevice> GetStagedConvDevice(std::string& skip_reason) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    skip_reason = "WebGPU execution provider is not available.";
    return std::nullopt;
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId());
  const auto& adapter = context.AdapterInfo();
  if (std::string_view{adapter.vendor} != std::string_view{"intel"} ||
      std::string_view{adapter.architecture} != webgpu::intel::gpu_arch::kXe3Lpg) {
    skip_reason = "the staged Conv tiling targets Intel Xe3-LPG.";
    return std::nullopt;
  }
  const bool size_control = context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl);
  const auto& device_configs = context.SubgroupMatrixConfigs();
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  if (!context.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) || !size_control ||
      !webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
          {device_configs.configs, device_configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
          size_control, {{kF16, kF16, 8, 16, 16, 32, false}})) {
    skip_reason = "the staged Conv tiling needs the 8x16x16 F16 subgroup-matrix config with subgroup size control.";
    return std::nullopt;
  }
  return StagedConvDevice{std::string{std::string_view{adapter.architecture}}, context.DeviceLimits()};
}

}  // namespace

// Requires the staged shader to run: on an Xe3-LPG device with the subgroup-matrix config
// and enough workgroup size / shared memory, every case below must get the staged tiling
// (a selector or limit-gate regression fails here instead of silently running the direct
// tiling) and match the reference. Skips on any other device.
TEST(SubgroupMatrixConv, StagedPath) {
  std::string skip_reason;
  const auto device = GetStagedConvDevice(skip_reason);
  if (!device) {
    GTEST_SKIP() << skip_reason;
  }

  const auto cases = StagedConvCases();
  for (const auto& c : cases) {
    SCOPED_TRACE(c.what);
    ASSERT_TRUE(StagedOperandsAligned(c));
    const GemmShape g = GemmShapeOf(c);
    const auto tiling = webgpu::intel::SelectConvStagedTiling(device->architecture, g.M, g.N, g.K, g.batch);
    ASSERT_TRUE(tiling.has_value()) << "the Xe3-LPG selector no longer picks the staged tiling";
    ASSERT_GT(tiling->tile_k, 0u);
    if (!webgpu::IsConvStagedTilingSupported(device->limits, *tiling, c.hwio)) {
      GTEST_SKIP() << "device limits (workgroup size " << device->limits.maxComputeInvocationsPerWorkgroup
                   << ", shared memory " << device->limits.maxComputeWorkgroupStorageSize
                   << " bytes) are too low for the staged tiling.";
    }
  }
  for (const auto& c : cases) {
    RunLargeConvCase(c);
  }
}

// Padding and strides: the im2col gather must return zero outside the input.
TEST(SubgroupMatrixConv, PadStride) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/16, /*W=*/16, /*Cout=*/64, /*kh=*/3, /*kw=*/3,
              /*stride=*/2, /*pad=*/1);
  RunConvTest(/*N=*/1, /*Cin=*/32, /*H=*/14, /*W=*/14, /*Cout=*/64, /*kh=*/5, /*kw=*/5,
              /*stride=*/1, /*pad=*/2);
}

// Dilated convolution.
TEST(SubgroupMatrixConv, Dilation) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/20, /*W=*/20, /*Cout=*/64, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/2, /*dilation=*/2);
}

// Optional bias add.
TEST(SubgroupMatrixConv, Bias) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/16, /*W=*/16, /*Cout=*/64, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/0, /*dilation=*/1, /*has_bias=*/true);
}

// Non-constant weight: PrePackInternal never runs, IsWeightConstant() is false and the
// impl rebuilds the OIHW -> OHWI transpose on every run instead of caching it. Same
// numerics as the constant-weight cases above, so any divergence points at the cache.
TEST(SubgroupMatrixConv, RuntimeWeight) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"", /*activation_params=*/{},
              /*abs_err=*/0.06f, /*rel_err=*/0.02f, /*weight_is_initializer=*/false);
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/11, /*W=*/9, /*Cout=*/17, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/0, /*dilation=*/1, /*has_bias=*/false,
              /*activation=*/"", /*activation_params=*/{},
              /*abs_err=*/0.06f, /*rel_err=*/0.02f, /*weight_is_initializer=*/false);
}

// Batched conv: each batch slice is dispatched on z. Small per-slice M x N grids
// with a larger batch also stress the selector's split-K clamping.
TEST(SubgroupMatrixConv, Batched) {
  RunConvTest(/*N=*/4, /*Cin=*/16, /*H=*/16, /*W=*/16, /*Cout=*/64, /*kh=*/3, /*kw=*/3);
  RunConvTest(/*N=*/8, /*Cin=*/32, /*H=*/8, /*W=*/8, /*Cout=*/64, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1);
}

// Plain Conv is also eligible for Im2ColMatMul, so PrePackInternal prepacks the
// constant weight to OHWI and Compute() reads that tensor directly (GetKernelLayout()
// == OHWI) instead of re-transposing it.
TEST(SubgroupMatrixConv, SharedPrepackOHWI) {
  RunConvTest(/*N=*/1, /*Cin=*/32, /*H=*/10, /*W=*/10, /*Cout=*/48, /*kh=*/3, /*kw=*/3);
}

// auto_pad != NOTSET: PrePackInternal can't predict the runtime pads, so the weight
// stays OIHW and Compute() builds its own cached OHWI transpose -- the one
// weight-handling branch the other tests don't exercise.
TEST(SubgroupMatrixConv, AutoPadSkipsPrepack) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/16, /*W=*/16, /*Cout=*/64, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/0, /*dilation=*/1, /*has_bias=*/false,
              /*activation=*/"", /*activation_params=*/{},
              /*abs_err=*/0.06f, /*rel_err=*/0.02f, /*weight_is_initializer=*/true,
              /*auto_pad=*/"VALID");
}

#if !defined(DISABLE_CONTRIB_OPS)
// Fused activations. The epilogue is generated from GetActivationSnippet, so every
// ActivationKind is expected to work -- including the ones a hand-written shader
// switch would have silently dropped. Each case below is a distinct branch of that
// snippet; the parameterized kinds also check that activation_params reach the
// uniforms in the right slots.
TEST(SubgroupMatrixConv, FusedActivationUnparameterized) {
  for (const char* act : {"Relu", "Sigmoid", "Tanh", "HardSwish", "Softplus"}) {
    RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
                /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true, /*activation=*/act);
  }
}

TEST(SubgroupMatrixConv, FusedActivationParameterized) {
  // alpha, beta land in activation_param_0 / activation_param_1.
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"Clip", /*activation_params=*/{-0.5f, 0.5f});
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"HardSigmoid", /*activation_params=*/{0.2f, 0.5f});
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"LeakyRelu", /*activation_params=*/{0.1f});
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"Elu", /*activation_params=*/{1.0f});
  // ThresholdedRelu jumps by alpha at the threshold, so random inputs could land an
  // output right at it and flip with f16 rounding. Quantized inputs make every
  // output a multiple of 0.25; alpha 0.125 sits halfway between two of them.
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"ThresholdedRelu", /*activation_params=*/{0.125f},
              /*abs_err=*/0.06f, /*rel_err=*/0.02f, /*weight_is_initializer=*/true,
              /*auto_pad=*/"NOTSET", /*quantize_inputs=*/true);
  // QuickGelu has two shader variants: alpha == 1 drops the multiply and the uniform.
  for (float alpha : {1.0f, 1.702f}) {
    RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
                /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
                /*activation=*/"QuickGelu", /*activation_params=*/{alpha});
  }
}

// The kinds that need GetActivationDeclaration to emit a module-scope helper
// (fused_act_erf for Erf/Gelu, fused_act_tanh for FastGelu) ahead of the epilogue --
// the part of fuse_utils a hand-written shader switch cannot express at all. Erf and
// Gelu go through the Abramowitz & Stegun 7.1.26 approximation evaluated in f16,
// which costs roughly another 1e-2 of absolute accuracy against the CPU's std::erf,
// hence the looser bound.
TEST(SubgroupMatrixConv, FusedActivationWithDeclaration) {
  for (const char* act : {"Erf", "Gelu", "FastGelu"}) {
    RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/12, /*W=*/12, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
                /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true, /*activation=*/act,
                /*activation_params=*/{}, /*abs_err=*/0.08f, /*rel_err=*/0.03f);
  }
}

// Im2ColMatMul declines Softplus, so PrePackInternal uses the general HWIO transpose
// and SubgroupMatrixConv reads that layout directly. For odd Cout, the subgroup kernel
// pads constant weights in EnsurePaddedWeight and falls back for unaligned runtime weights.
TEST(SubgroupMatrixConv, SharedPrepackHWIO) {
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/10, /*W=*/10, /*Cout=*/32, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/false,
              /*activation=*/"Softplus");
  for (int64_t channels_out : {17, 31, 33}) {
    RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/10, /*W=*/10, /*Cout=*/channels_out, /*kh=*/3, /*kw=*/3,
                /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/false,
                /*activation=*/"Softplus");
  }
  // Padded HWIO weight together with a bias and batch > 1.
  RunConvTest(/*N=*/2, /*Cin=*/16, /*H=*/11, /*W=*/7, /*Cout=*/33, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"Softplus");
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/10, /*W=*/10, /*Cout=*/17, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/false,
              /*activation=*/"Softplus", /*activation_params=*/{},
              /*abs_err=*/0.06f, /*rel_err=*/0.02f, /*weight_is_initializer=*/false);
}

// A fused activation on a shifted/odd N tile: the epilogue, the bias index and the
// tile shift all interact in the same loop.
TEST(SubgroupMatrixConv, FusedActivationOddN) {
  RunConvTest(/*N=*/2, /*Cin=*/16, /*H=*/11, /*W=*/9, /*Cout=*/17, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"Relu");
  RunConvTest(/*N=*/1, /*Cin=*/16, /*H=*/11, /*W=*/9, /*Cout=*/33, /*kh=*/3, /*kw=*/3,
              /*stride=*/1, /*pad=*/1, /*dilation=*/1, /*has_bias=*/true,
              /*activation=*/"LeakyRelu", /*activation_params=*/{0.1f});
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
