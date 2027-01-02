// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Apart from moe_quantization.cc: the headers of MatMulNBits and of the grouped GEMM both define ActivationType.
#include "contrib_ops/cuda/moe/qmoe_shared_expert.h"

#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/quantization/matmul_nbits.h"
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {

int SharedExpertW8A8MinRows([[maybe_unused]] const std::optional<std::string>& option, [[maybe_unused]] int device_id,
                            [[maybe_unused]] int device_sm, [[maybe_unused]] int64_t hidden,
                            [[maybe_unused]] int64_t inter) {
#if USE_FPA_INTB_GEMM
  if (!UseFusedW8A8(device_id, device_sm, hidden, inter, 32)) return 0;
  const std::string prefill =
      option.has_value() ? *option : ParseEnvironmentVariableWithDefault<std::string>(kW8A8PrefillEnvVar, "");
  return ComputeMatMulNBitsW8A8MinM(ParseEnvironmentVariableWithDefault<int>(kW8A8MinMEnvVar, -1), device_sm,
                                    /*packing_sm=*/80, hidden, inter, /*nbits=*/8, /*accuracy_level=*/0, prefill,
                                    /*fused=*/true, /*has_zero_points=*/false, /*has_bias=*/false, /*swiglu=*/false);
#else
  return 0;
#endif
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
