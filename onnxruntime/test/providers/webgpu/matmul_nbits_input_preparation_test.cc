// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(USE_WEBGPU) && !defined(DISABLE_CONTRIB_OPS) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(__wasm__) && !defined(USE_EXTERNAL_DAWN)

#include <algorithm>
#include <memory>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "contrib_ops/webgpu/quantization/dp4a_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/subgroup_matrix_matmul_nbits.h"
#include "core/framework/ort_value_name_idx_map.h"
#include "core/graph/model.h"
#include "core/providers/webgpu/allocator.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/webgpu_provider_factory_creator.h"
#include "test/test_environment.h"
#include "test/util/include/asserts.h"

namespace onnxruntime {
namespace test {
namespace {

using namespace webgpu;
namespace quantization = contrib::webgpu;

class PreparationTestKernel final : public OpKernel {
 public:
  explicit PreparationTestKernel(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext*) const override { return Status::OK(); }
};

class PreparationTestContext final : public OpKernelContext {
 public:
  explicit PreparationTestContext(AllocatorPtr allocator)
      : OpKernelContext(nullptr, DefaultLoggingManager().DefaultLogger(), nullptr), allocator_(std::move(allocator)) {}
  Status GetTempSpaceAllocator(AllocatorPtr* output) const override {
    *output = allocator_;
    return Status::OK();
  }

 private:
  AllocatorPtr allocator_;
};

// Owns the objects that a ComputeContext refers to.
struct TestComputeContext {
  TestComputeContext(WebGpuExecutionProvider& ep, AllocatorPtr allocator, const ConfigOptions& options)
      : info(model.MainGraph().AddNode("unused", "Identity", "", {}, {}), *kernel_def, ep, initializers, values,
             transfers, allocators, options),
        kernel(info),
        kernel_context(std::move(allocator)),
        context(WebGpuContextFactory::GetContext(0), ep, kernel, kernel_context) {}

  Model model{"input_preparation", false, DefaultLoggingManager().DefaultLogger()};
  std::unique_ptr<KernelDef> kernel_def =
      KernelDefBuilder().SetName("Identity").Provider(kWebGpuExecutionProvider).SinceVersion(1).Build();
  const std::unordered_map<int, OrtValue> initializers;
  const OrtValueNameIdxMap values;
  const DataTransferManager transfers;
  const AllocatorMap allocators;
  OpKernelInfo info;
  PreparationTestKernel kernel;
  PreparationTestContext kernel_context;
  webgpu::ComputeContext context;
};

class MatMulNBitsInputPreparationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ep_ = WebGpuProviderFactoryCreator::Create(options_)->CreateProvider();
    ep_->SetLogger(&DefaultLoggingManager().DefaultLogger());
    allocator_ = std::make_shared<GpuBufferAllocator>(
        0, [this]() -> const BufferManager& { return Ep().BufferManager(); },
        [this]() -> CommandRecordingState& { return Ep().Recording(); }, false);
  }

  WebGpuExecutionProvider& Ep() { return static_cast<WebGpuExecutionProvider&>(*ep_); }

  template <typename T>
  Tensor Upload(const TensorShape& shape, std::vector<T> values) {
    Tensor tensor(DataTypeImpl::GetType<T>(), shape, allocator_);
    Ep().BufferManager().Upload(Ep().Recording(), values.data(),
                                reinterpret_cast<WGPUBuffer>(tensor.MutableDataRaw()), tensor.SizeInBytes());
    return tensor;
  }

  template <typename T>
  std::vector<T> Download(Tensor& tensor) {
    std::vector<T> values(tensor.Shape().Size());
    Ep().BufferManager().Download(Ep().Recording(), reinterpret_cast<WGPUBuffer>(tensor.MutableDataRaw()),
                                  values.data(), tensor.SizeInBytes());
    return values;
  }

  template <typename T>
  void Check(bool subgroup_matrix) {
    if constexpr (std::is_same_v<T, MLFloat16>) {
      if (!WebGpuContextFactory::GetContext(0).DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
        GTEST_SKIP() << "FP16 is unavailable.";
      }
    }
    TestComputeContext test_context(Ep(), allocator_, options_);
    auto& context = test_context.context;
    constexpr uint32_t M = 65, K = 256;
    std::optional<SubgroupMatrixConfig> config;
    if (subgroup_matrix) {
      if (!quantization::CanApplySubgroupMatrixMatMulNBits(context, 4, 32, 1, 64, K, 4,
                                                           std::is_same_v<T, MLFloat16>, config, M, false) ||
          !config->needsPrepack) {
        GTEST_SKIP() << "A compatible subgroup-matrix layout is unavailable.";
      }
    } else if (!quantization::CanApplyDP4AMatrixMatMulNBits(context, 4, 32, 64, K, 4, 4)) {
      GTEST_SKIP() << "DP4A is unavailable.";
    }
    // Each invocation owns a new workspace; projections reuse it within that invocation.
    for (int invocation = 0; invocation < 2; ++invocation) {
      std::vector<T> input(M * K);
      for (size_t i = 0; i < input.size(); ++i) {
        input[i] = T(static_cast<float>(static_cast<int>(i % 17) - 8 + invocation) * 0.125f);
      }
      auto a = Upload<T>({M, K}, input);
      quantization::DP4AQuantizedInput workspace;
      Tensor packed;
      if (subgroup_matrix) {
        // M=65 exercises padding; 256 rows cover the supported workgroup row tiles.
        ASSERT_STATUS_OK(quantization::PrepackMatMulNBitsInput(&a, M, K, 256, *config, context, packed));
      }
      const void* quantized_values = nullptr;
      const void* quantized_scales = nullptr;
      // DP4A projections 2 and 3 have per-channel weights and per-row activation scales.
      const uint32_t projections = subgroup_matrix ? 2 : 4;
      for (uint32_t projection = 0; projection < projections; ++projection) {
        const uint32_t N = subgroup_matrix ? 64 : (projection % 2 == 0 ? 16 : 64);
        const uint32_t bits = projection % 2 == 0 ? 8 : 4;
        const uint32_t block_size = projection < 2 ? 32 : K;
        auto b = Upload<uint8_t>({N, K / block_size, block_size * bits / 8},
                                 std::vector<uint8_t>(N * K * bits / 8, bits == 8 ? 131 : 0x99));
        auto scales = Upload<T>({N, K / block_size}, std::vector<T>(N * K / block_size, T(0.125f)));
        Tensor shared(DataTypeImpl::GetType<T>(), TensorShape{M, N}, allocator_);
        Tensor fresh(DataTypeImpl::GetType<T>(), TensorShape{M, N}, allocator_);
        if (subgroup_matrix) {
          ASSERT_STATUS_OK(quantization::ApplySubgroupMatrixMatMulNBits(
              &a, &b, &scales, nullptr, nullptr, M, N, K, bits, K / 32, *config, context, &shared,
              0, nullptr, &packed));
          ASSERT_STATUS_OK(quantization::ApplySubgroupMatrixMatMulNBits(
              &a, &b, &scales, nullptr, nullptr, M, N, K, bits, K / 32, *config, context, &fresh, 0));
        } else {
          ASSERT_STATUS_OK(quantization::ApplyDP4AMatrixMatMulNBits(
              &a, &b, &scales, nullptr, nullptr, 1, M, M, N, K, block_size, K / block_size, 4, bits,
              context, &shared, 0, nullptr, &workspace));
          ASSERT_TRUE(workspace.values.has_value());
          ASSERT_TRUE(workspace.scales.has_value());
          // Qualcomm keeps the blockwise kernel for per-channel weights.
          const bool per_row = projection >= 2 && context.AdapterInfo().vendor != std::string_view{"qualcomm"};
          EXPECT_EQ(workspace.per_row, per_row);
          // The first projection of each activation granularity quantizes; the next one reuses it.
          if (projection == 0 || (projection == 2 && per_row)) {
            EXPECT_NE(workspace.values->DataRaw(), quantized_values);
            quantized_values = workspace.values->DataRaw();
            quantized_scales = workspace.scales->DataRaw();
          } else {
            EXPECT_EQ(workspace.values->DataRaw(), quantized_values);
            EXPECT_EQ(workspace.scales->DataRaw(), quantized_scales);
          }
          ASSERT_STATUS_OK(quantization::ApplyDP4AMatrixMatMulNBits(
              &a, &b, &scales, nullptr, nullptr, 1, M, M, N, K, block_size, K / block_size, 4, bits, context,
              &fresh, 0));
        }
        EXPECT_EQ(Download<T>(shared), Download<T>(fresh));
      }
    }
  }

  // A block padded beyond K takes the per-channel DP4A kernel for a single weight matrix. Stacked expert
  // weights skip DP4A, since that kernel reads one matrix.
  void CheckPaddedWeights() {
    constexpr uint32_t experts = 2, M = 4, N = 64, K = 384, block_size = 512;
    TestComputeContext test_context(Ep(), allocator_, options_);
    auto& context = test_context.context;
    const bool per_channel = quantization::CanApplyDP4AMatrixMatMulNBits(context, 4, 128, N, K, 8, 4, M) &&
                             context.AdapterInfo().vendor != std::string_view{"qualcomm"};
    // A quantizes to 127 with scale 2^-7. Expert e has quantized weights 1 + e (zero point 128), including
    // the padding.
    auto a = Upload<float>({M, K}, std::vector<float>(M * K, 127.0f / 128.0f));
    std::vector<uint8_t> weights(experts * N * block_size);
    for (uint32_t expert = 0; expert < experts; ++expert) {
      std::fill_n(weights.begin() + expert * N * block_size, N * block_size, static_cast<uint8_t>(129 + expert));
    }
    auto b = Upload<uint8_t>({N, 1, block_size},
                             std::vector<uint8_t>(weights.begin(), weights.begin() + N * block_size));
    auto scales = Upload<float>({N, 1}, std::vector<float>(N, 0.125f));
    auto stacked_b = Upload<uint8_t>({experts * N, 1, block_size}, std::move(weights));
    auto stacked_scales = Upload<float>({experts * N, 1}, std::vector<float>(experts * N, 0.125f));
    Tensor y(DataTypeImpl::GetType<float>(), TensorShape{M, N}, allocator_);
    const auto check_output = [&](uint32_t expert) {
      for (float value : Download<float>(y)) {
        ASSERT_NEAR(value, K * 127.0f / 128.0f * 0.125f * (1 + expert), 1e-4f);
      }
    };

    quantization::DP4AQuantizedInput workspace;
    ASSERT_STATUS_OK(quantization::ApplyMatMulNBits(&a, &b, &scales, nullptr, nullptr, K, N, block_size, 4, 8, context,
                                                    &y, 0, nullptr, 0, &workspace));
    EXPECT_EQ(workspace.per_row, per_channel);
    check_output(0);
    for (uint32_t expert = 0; expert < experts; ++expert) {
      quantization::DP4AQuantizedInput stacked_workspace;
      ASSERT_STATUS_OK(quantization::ApplyMatMulNBits(&a, &stacked_b, &stacked_scales, nullptr, nullptr, K, N,
                                                      block_size, 4, 8, context, &y, expert, nullptr, 0,
                                                      &stacked_workspace));
      EXPECT_FALSE(stacked_workspace.values.has_value());
      check_output(expert);
    }
  }

 private:
  ConfigOptions options_;
  std::unique_ptr<IExecutionProvider> ep_;
  AllocatorPtr allocator_;
};

TEST_F(MatMulNBitsInputPreparationTest, SharedDP4AInputFloat32) { Check<float>(false); }
TEST_F(MatMulNBitsInputPreparationTest, SharedDP4AInputFloat16) { Check<MLFloat16>(false); }
TEST_F(MatMulNBitsInputPreparationTest, SharedSubgroupMatrixInputFloat16) { Check<MLFloat16>(true); }
TEST_F(MatMulNBitsInputPreparationTest, PaddedWeightsDispatch) { CheckPaddedWeights(); }

}  // namespace
}  // namespace test
}  // namespace onnxruntime
#endif
