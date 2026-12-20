// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>

#include "gtest/gtest.h"

#include "core/framework/execution_provider.h"
#include "core/framework/run_options.h"
#include "test/util/include/temp_dir.h"

#if !defined(ORT_USE_EP_API_ADAPTERS)
#include "contrib_ops/webgpu/bert/flash_attention.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"
#endif

namespace onnxruntime::test {

#if !defined(ORT_USE_EP_API_ADAPTERS)
inline constexpr auto kPrefillF16 = wgpu::SubgroupMatrixComponentType::F16;
inline constexpr auto kPrefillF32 = wgpu::SubgroupMatrixComponentType::F32;
inline constexpr std::array<webgpu::SubgroupMatrixConfig, 5> kPrefillMatrixTestConfigs{{
    {kPrefillF16, kPrefillF32, 16, 16, 16, 32, false},
    {kPrefillF16, kPrefillF32, 8, 16, 16, 16, false},
    {kPrefillF16, kPrefillF32, 8, 16, 16, 32, false},
    {kPrefillF16, kPrefillF32, 8, 8, 8, 32, false},
    {kPrefillF32, kPrefillF32, 8, 8, 8, 32, false},
}};

inline const webgpu::WebGpuContext& GetWebGpuTestContext(const IExecutionProvider& ep) {
  const auto& webgpu_ep = static_cast<const WebGpuExecutionProvider&>(ep);
  return webgpu::WebGpuContextFactory::GetContext(webgpu_ep.GetDeviceId());
}

inline std::optional<webgpu::SubgroupMatrixConfig> GetSubgroupMatrixTestConfig(
    const webgpu::WebGpuContext& context, const webgpu::SubgroupMatrixConfig& preference) {
  if (!context.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix)) {
    return std::nullopt;
  }
  const auto& configs = context.SubgroupMatrixConfigs();
  const auto& adapter = context.AdapterInfo();
  return webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
      {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
      context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl), {preference});
}

inline std::optional<webgpu::SubgroupMatrixConfig> GetPrefillMatrixTestConfig(
    const webgpu::WebGpuContext& context, const webgpu::SubgroupMatrixConfig& preference) {
  if (!contrib::webgpu::FlashAttentionPrefillFitsDeviceLimits(preference, context.DeviceLimits())) {
    return std::nullopt;
  }
  return GetSubgroupMatrixTestConfig(context, preference);
}

inline bool SupportsMixedPrecisionDecodeMatrix(const webgpu::WebGpuContext& context, uint32_t valid_rows,
                                               bool indirect_dispatch = false) {
  constexpr webgpu::SubgroupMatrixConfig config{kPrefillF16, kPrefillF32, 8, 8, 8, 32, false};
  const auto& limits = context.DeviceLimits();
  return context.DeviceHasFeature(wgpu::FeatureName::Subgroups) &&
         context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId) &&
         contrib::webgpu::FlashAttentionDecodeMatrixFitsDeviceLimits(valid_rows, limits) &&
         limits.maxStorageBuffersPerShaderStage >= (indirect_dispatch ? 7u : 6u) &&
         GetSubgroupMatrixTestConfig(context, config).has_value();
}
#endif

// The profiled operator cases use FP16 inputs and head size 128 or 256.
inline bool SupportsMixedPrecisionPrefill(const IExecutionProvider& ep) {
#if !defined(ORT_USE_EP_API_ADAPTERS)
  const auto& context = GetWebGpuTestContext(ep);
  for (const auto& preference : kPrefillMatrixTestConfigs) {
    if (preference.componentType == kPrefillF16 && GetPrefillMatrixTestConfig(context, preference)) {
      return true;
    }
  }
#else
  ORT_UNUSED_PARAMETER(ep);
#endif
  return false;
}

inline bool IsNvidiaWebGpuProvider(const IExecutionProvider& ep) {
#if !defined(ORT_USE_EP_API_ADAPTERS)
  return GetWebGpuTestContext(ep).AdapterInfo().vendor == std::string_view{"nvidia"};
#else
  ORT_UNUSED_PARAMETER(ep);
  return false;
#endif
}

class FlashAttentionProgramTrace {
 public:
  explicit FlashAttentionProgramTrace(const IExecutionProvider& ep, bool enabled = true) {
#if !defined(ORT_USE_EP_API_ADAPTERS)
    if (enabled && GetWebGpuTestContext(ep).DeviceHasFeature(wgpu::FeatureName::TimestampQuery)) {
      const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
      directory_.emplace(ToPathString("webgpu_flash_attention_" + std::to_string(now)), false);
      options_.enable_profiling = true;
      options_.profile_file_prefix = (std::filesystem::path{directory_->Path()} / "trace").native();
    }
#else
    // The dynamic EP adapter does not expose the Dawn context.
    ORT_UNUSED_PARAMETER(ep);
    ORT_UNUSED_PARAMETER(enabled);
#endif
  }

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(FlashAttentionProgramTrace);

  const RunOptions* Options() const { return directory_ ? &options_ : nullptr; }

  void Check(std::initializer_list<std::string_view> expected, std::string_view excluded = {}) const {
    if (!directory_) {
      return;
    }

    std::string profile;
    for (const auto& entry : std::filesystem::directory_iterator(directory_->Path())) {
      std::ifstream input(entry.path());
      ASSERT_TRUE(input.is_open());
      profile.append(std::istreambuf_iterator<char>{input}, {});
    }
    ASSERT_FALSE(profile.empty());
    for (auto program : expected) {
      EXPECT_NE(profile.find("&" + std::string{program}), std::string::npos) << program;
    }
    if (!excluded.empty()) {
      EXPECT_EQ(profile.find("&" + std::string{excluded}), std::string::npos) << excluded;
    }
  }

 private:
  std::optional<TemporaryDirectory> directory_;
  RunOptions options_;
};

}  // namespace onnxruntime::test
