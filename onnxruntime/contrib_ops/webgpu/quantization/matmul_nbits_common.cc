// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"

#include <string_view>

#include "core/common/common.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

bool HasDP4ADeviceSupport(int context_id) {
  auto& ctx = onnxruntime::webgpu::WebGpuContextFactory::GetContext(context_id);
  return ctx.DeviceHasFeature(wgpu::FeatureName::Subgroups) &&
         ctx.AdapterInfo().vendor != std::string_view{"apple"};
}

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
