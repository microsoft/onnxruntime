// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-local-typedefs"
#endif

#include "core/common/common.h"
#include "core/framework/op_kernel.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemm_kernels.h"
#include "contrib_ops/cpu/moe/moe_helper.h"
#include "core/providers/cuda/cuda_common.h"
#include "contrib_ops/cuda/llm/moe_gemm/common.h"
#if !defined(BUILD_CUDA_EP_AS_PLUGIN) && !defined(ORT_MINIMAL_BUILD)
#include <optional>
#include "contrib_ops/cuda/moe/kernel_pilot_moe_expert_selection_cuda.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#endif
#include <limits>

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {

class MoEBase {
 protected:
  MoEBase(const OpKernelInfo& op_kernel_info, const cudaDeviceProp& device_prop) {
#if !defined(BUILD_CUDA_EP_AS_PLUGIN) && !defined(ORT_MINIMAL_BUILD)
    const auto& options = op_kernel_info.GetConfigOptions();
    const bool enable_moe_expert_tracking =
        options.GetConfigOrDefault(kOrtSessionOptionsConfigEnableMoeExpertCounting, "0") == "1" ||
        options.GetConfigOrDefault(kOrtSessionOptionsConfigEnableMoeExpertStatistics, "0") == "1";
    if (enable_moe_expert_tracking) {
      routing_snapshot_.emplace(op_kernel_info.GetAllocator(OrtMemTypeCPU));
    }
#endif
    ORT_ENFORCE(op_kernel_info.GetAttr<int64_t>("k", &k_).IsOK());

    using onnxruntime::llm::kernels::cutlass_kernels::ActivationType;
    std::string activation_type_str;
    ORT_ENFORCE(op_kernel_info.GetAttr<std::string>("activation_type", &activation_type_str).IsOK());
    if (activation_type_str == "relu") {
      activation_type_ = ActivationType::Relu;
    } else if (activation_type_str == "relu2") {
      activation_type_ = ActivationType::Relu2;
    } else if (activation_type_str == "gelu") {
      activation_type_ = ActivationType::Gelu;
    } else if (activation_type_str == "silu") {
      activation_type_ = ActivationType::Silu;
    } else if (activation_type_str == "swiglu") {
      activation_type_ = ActivationType::Swiglu;
    } else if (activation_type_str == "geglu") {
      activation_type_ = ActivationType::Geglu;
    } else if (activation_type_str == "situ") {
      activation_type_ = ActivationType::Swiglu;
      is_situ_ = true;
    } else if (activation_type_str == "identity") {
      activation_type_ = ActivationType::Identity;
    } else {
      ORT_THROW("Unsupported MoE activation type: ", activation_type_str);
    }

    const std::string routing_type_str = op_kernel_info.GetAttrOrDefault<std::string>("routing_type", "softmax");
    if (routing_type_str == "softmax") {
      routing_type_ = 0;
    } else if (routing_type_str == "sigmoid") {
      routing_type_ = 1;
    } else {
      ORT_THROW("Unsupported MoE routing_type: ", routing_type_str);
    }
    routed_scaling_factor_ = op_kernel_info.GetAttrOrDefault<float>("routed_scaling_factor", 1.0f);

    normalize_routing_weights_ = op_kernel_info.GetAttrOrDefault<int64_t>("normalize_routing_weights", 0) == 1;

    use_sparse_mixer_ = op_kernel_info.GetAttrOrDefault<int64_t>("use_sparse_mixer", 0) == 1;
    if (use_sparse_mixer_) {
      ORT_ENFORCE(k_ == 2, "Sparse mixer only supports k=2");
    }

    // Activation parameters for parameterized SwiGLU
    // Formula: G * sigmoid(alpha * G) * (L + beta)
    // Default alpha=1.0f gives standard silu: x * sigmoid(x)
    // Default beta=0.0f gives standard multiplication without offset
    activation_alpha_ = op_kernel_info.GetAttrOrDefault<float>("activation_alpha", 1.0f);
    activation_beta_ = op_kernel_info.GetAttrOrDefault<float>("activation_beta", 0.0f);
    if (is_situ_) {
      ORT_ENFORCE(std::isfinite(activation_alpha_) && activation_alpha_ > 0.0f &&
                      std::isfinite(activation_beta_) && activation_beta_ >= 0.0f,
                  "MoE situ activation requires finite activation_alpha > 0 and activation_beta >= 0.");
    }
    ORT_ENFORCE(std::isfinite(routed_scaling_factor_), "MoE routed_scaling_factor must be finite.");
    ORT_ENFORCE(routing_type_ == 1 || routed_scaling_factor_ == 1.0f,
                "MoE softmax routing only supports routed_scaling_factor=1.0.");

    // SwiGLU fusion mode: 0=not fused (fc1+fc3 separate), 1=fused interleaved, 2=fused chunked
    swiglu_fusion_ = static_cast<int>(op_kernel_info.GetAttrOrDefault<int64_t>("swiglu_fusion", 0));
    ORT_ENFORCE(swiglu_fusion_ >= 0 && swiglu_fusion_ <= 2,
                "swiglu_fusion must be 0, 1, or 2, but got ", swiglu_fusion_);
    ORT_ENFORCE(activation_type_ == ActivationType::Swiglu ||
                    activation_type_ == ActivationType::Geglu || swiglu_fusion_ == 0,
                "swiglu_fusion is only valid when activation_type is 'swiglu' or 'geglu'.");
    ORT_ENFORCE(activation_type_ != ActivationType::Geglu || swiglu_fusion_ != 0,
                "GEGLU requires fused FC1 gate/up weights and swiglu_fusion=1 or 2.");

    // SwiGLU limit for clamping (optional, use infinity if not provided)
    swiglu_limit_ = op_kernel_info.GetAttrOrDefault<float>("swiglu_limit", std::numeric_limits<float>::infinity());
    const auto limit_after_activation =
        op_kernel_info.GetAttrOrDefault<int64_t>("swiglu_limit_after_activation", 0);
    ORT_ENFORCE(limit_after_activation == 0 || limit_after_activation == 1,
                "swiglu_limit_after_activation must be 0 or 1.");
    swiglu_limit_after_activation_ = limit_after_activation == 1;
    ORT_ENFORCE(!swiglu_limit_after_activation_ ||
                    (activation_type_ == ActivationType::Swiglu && swiglu_limit_ >= 0.0f),
                "Post-activation clipping requires activation_type='swiglu' and a nonnegative, non-NaN limit.");

    block_size_ = op_kernel_info.GetAttrOrDefault<int64_t>("block_size", 0);

    sm_ = device_prop.major * 10 + device_prop.minor;
  }

  bool normalize_routing_weights_;
  bool use_sparse_mixer_;
  int64_t k_;
  onnxruntime::llm::kernels::cutlass_kernels::ActivationType activation_type_;
  float activation_alpha_;
  float activation_beta_;
  int swiglu_fusion_;   // 0: not fused, 1: fused interleaved, 2: fused chunked
  float swiglu_limit_;  // Clamp limit for SwiGLU
  bool swiglu_limit_after_activation_;
  bool is_situ_ = false;
  int routing_type_ = 0;
  float routed_scaling_factor_ = 1.0f;
  int64_t block_size_;
  int sm_;
#if !defined(BUILD_CUDA_EP_AS_PLUGIN) && !defined(ORT_MINIMAL_BUILD)
  // Constructed when counting or counter-update logging is enabled.
  mutable std::optional<KernelPilotMoeExpertSelectionCuda> routing_snapshot_;
#endif
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
