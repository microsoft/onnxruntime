// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/hyper_connection_low_rank_mix.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "contrib_ops/cpu/hyper_connection_helper.h"
#include "contrib_ops/cuda/bert/hyper_connection_lazy_norm_sm90.h"
#include "contrib_ops/cuda/bert/hyper_connection_low_rank_mix_impl.h"
#include "contrib_ops/cuda/quantization/q8_prefill_weight_range.h"
#include "contrib_ops/cuda/moe/decode_l2_prefetch.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "core/platform/env_var_utils.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

namespace onnxruntime::contrib::cuda {

#define REGISTER_HYPER_CONNECTION_LOW_RANK_MIX_CUDA_KERNEL(T)             \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                          \
      HyperConnectionLowRankMix, kMSDomain, 1, T, kCudaExecutionProvider, \
      (*KernelDefBuilder::Create())                                       \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()),         \
      HyperConnectionLowRankMix<T>);

REGISTER_HYPER_CONNECTION_LOW_RANK_MIX_CUDA_KERNEL(float)
REGISTER_HYPER_CONNECTION_LOW_RANK_MIX_CUDA_KERNEL(MLFloat16)
REGISTER_HYPER_CONNECTION_LOW_RANK_MIX_CUDA_KERNEL(BFloat16)

#undef REGISTER_HYPER_CONNECTION_LOW_RANK_MIX_CUDA_KERNEL

namespace {

// For a constant BF16 norm_scale (input 1) its largest magnitude, for inject_weight (input 4) the largest sum of the
// squares of a column of a branch. Left infinite for an unexpected shape or a value that is not finite.
Status MeasureLazyNormWeight(const Tensor& tensor, int input_idx, int64_t branches, double& range) {
  range = std::numeric_limits<double>::infinity();
  const TensorShape& shape = tensor.Shape();
  const bool expected = input_idx == 1 ? shape.NumDimensions() == 1
                                       : shape.NumDimensions() == 2 && shape[1] == branches && shape[0] % branches == 0;
  if (!expected) {
    return Status::OK();
  }
  const size_t size = static_cast<size_t>(shape.Size());
  const BFloat16* values = tensor.Data<BFloat16>();
  std::vector<BFloat16> host;
  if (tensor.Location().device.Type() == OrtDevice::GPU) {
    host.resize(size);
    CUDA_RETURN_IF_ERROR(cudaMemcpy(host.data(), values, size * sizeof(BFloat16), cudaMemcpyDeviceToHost));
    values = host.data();
  }
  if (!std::all_of(values, values + size, [](BFloat16 v) { return std::isfinite(v.ToFloat()); })) {
    return Status::OK();
  }
  double result = 0.0;
  if (input_idx == 1) {
    for (size_t i = 0; i < size; ++i) {
      result = std::max(result, std::fabs(static_cast<double>(values[i].ToFloat())));
    }
  } else {
    const int64_t hidden = shape[0] / branches;
    for (int64_t branch = 0; branch < branches; ++branch) {
      for (int64_t col = 0; col < branches; ++col) {
        double squares = 0.0;
        for (int64_t k = branch * hidden; k < (branch + 1) * hidden; ++k) {
          const double v = values[k * branches + col].ToFloat();
          squares += v * v;
        }
        result = std::max(result, squares);
      }
    }
  }
  range = result;
  return Status::OK();
}

}  // namespace
template <typename T>
HyperConnectionLowRankMix<T>::HyperConnectionLowRankMix(const OpKernelInfo& info)
    : CudaKernel(info),
      num_branches_(info.GetAttrOrDefault<int64_t>("num_branches", 0)),
      epsilon_(info.GetAttrOrDefault<float>("epsilon", 1e-5f)),
      reduction_scale_(info.GetAttrOrDefault<float>("reduction_scale", 1.0f)),
      silu_alpha_(info.GetAttrOrDefault<float>("silu_alpha", 1.0f)),
      gate_div_(info.GetAttrOrDefault<float>("gate_div", 1.0f)),
      gate_mul_(info.GetAttrOrDefault<float>("gate_mul", 1.0f)) {
  ORT_ENFORCE(num_branches_ > 0, "HyperConnectionLowRankMix requires a positive num_branches");
  ORT_ENFORCE(gate_div_ != 0.0f, "gate_div must be non-zero");
  const Tensor* constant_input = nullptr;
  down_weight_is_constant_ = info.TryGetConstantInput(2, &constant_input);
  up_weight_is_constant_ = info.TryGetConstantInput(3, &constant_input);
  weights_are_constant_ = info.TryGetConstantInput(1, &constant_input) && down_weight_is_constant_ &&
                          up_weight_is_constant_ && info.TryGetConstantInput(4, &constant_input);
  // hc8 halves the weight traffic of the decode kernels but rounds the weights to INT8 (one FP16 scale per 32 rows),
  // so it is opt-in: session config ep.cuda.hyper_connection_hc8 ("0" or "1"), else ORT_HYPER_CONNECTION_HC8 (default
  // off).
  const std::string hc8_cfg = info.GetConfigOptions().GetConfigOrDefault("ep.cuda.hyper_connection_hc8", "");
  ORT_ENFORCE(hc8_cfg.empty() || hc8_cfg == "0" || hc8_cfg == "1",
              "ep.cuda.hyper_connection_hc8 must be \"0\" or \"1\", got \"", hc8_cfg, "\"");
  enable_hc8_ = hc8_cfg.empty()
                    ? onnxruntime::ParseEnvironmentVariableWithDefault<bool>("ORT_HYPER_CONNECTION_HC8", false)
                    : hc8_cfg == "1";
  hc8_noncluster_ = onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_HC8_NONCLUSTER", 0) != 0;
  // The fused hc8 up prefill path additionally quantizes the down activations to INT8 (one FP32 scale per row), so
  // it is opt-in on top of hc8: session config ep.cuda.hyper_connection_hc8_fused_up ("0" or "1"), else
  // ORT_HC8_FUSED_UP_PREFILL (default off).
  const std::string fused_up_cfg =
      info.GetConfigOptions().GetConfigOrDefault("ep.cuda.hyper_connection_hc8_fused_up", "");
  ORT_ENFORCE(fused_up_cfg.empty() || fused_up_cfg == "0" || fused_up_cfg == "1",
              "ep.cuda.hyper_connection_hc8_fused_up must be \"0\" or \"1\", got \"", fused_up_cfg, "\"");
  enable_hc8_fused_up_ =
      fused_up_cfg.empty()
          ? onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_HC8_FUSED_UP_PREFILL", 0) != 0
          : fused_up_cfg == "1";
  // The lazy pre-norm prefill of SM 9.0 fuses the norm and the pre-mix into BF16 GEMMs over the hc8 weights. It rounds
  // differently from the cuBLAS path and precedes it and the fused INT8 up path, so it is opt-in: session config
  // ep.cuda.hyper_connection_lazy_norm ("0" or "1"), else ORT_HC_LAZY_NORM (default off).
  const std::string lazy_norm_cfg = info.GetConfigOptions().GetConfigOrDefault("ep.cuda.hyper_connection_lazy_norm", "");
  ORT_ENFORCE(lazy_norm_cfg.empty() || lazy_norm_cfg == "0" || lazy_norm_cfg == "1",
              "ep.cuda.hyper_connection_lazy_norm must be \"0\" or \"1\", got \"", lazy_norm_cfg, "\"");
  enable_lazy_norm_ = lazy_norm_cfg.empty()
                          ? onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_HC_LAZY_NORM", 0) != 0
                          : lazy_norm_cfg == "1";
  // On SM120+ the W8A8 prefill also quantizes the normalized streams to INT8 (down GEMM, PreMix, and injection), so it
  // is opt-in on top of the fused up path: kOrtSessionOptionsCudaHc8W8A8DownPrefill ("0" or "1"), else
  // ORT_HC8_W8A8_DOWN_PREFILL (default off).
  const std::string w8a8_cfg = info.GetConfigOptions().GetConfigOrDefault(kOrtSessionOptionsCudaHc8W8A8DownPrefill, "");
  ORT_ENFORCE(w8a8_cfg.empty() || w8a8_cfg == "0" || w8a8_cfg == "1",
              kOrtSessionOptionsCudaHc8W8A8DownPrefill, " must be \"0\" or \"1\", got \"", w8a8_cfg, "\"");
  enable_hc8_w8a8_down_prefill_ =
      w8a8_cfg.empty() ? ParseEnvironmentVariableWithDefault<int>("ORT_HC8_W8A8_DOWN_PREFILL", 0) != 0 : w8a8_cfg == "1";
}

template <typename T>
Status HyperConnectionLowRankMix<T>::PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                                             bool& is_packed, PrePackedWeights* /*prepacked_weights*/) {
  is_packed = false;
  if constexpr (!std::is_same_v<T, BFloat16> && !std::is_same_v<T, MLFloat16>) {
    ORT_UNUSED_PARAMETER(tensor);
    ORT_UNUSED_PARAMETER(input_idx);
    ORT_UNUSED_PARAMETER(alloc);
    return Status::OK();
  } else {
    if (input_idx == 1 || input_idx == 4) {
      if constexpr (std::is_same_v<T, BFloat16>) {
        if (enable_hc8_ && enable_lazy_norm_) {
          ORT_RETURN_IF_ERROR(MeasureLazyNormWeight(tensor, input_idx, num_branches_,
                                                    input_idx == 1 ? norm_scale_amax_ : inject_column_squares_));
        }
      }
      return Status::OK();
    }
    if (input_idx != 2 && input_idx != 3) {
      return Status::OK();
    }
    if (!enable_hc8_ || num_branches_ != 4 || tensor.Shape().NumDimensions() != 2) {
      return Status::OK();
    }
    const int64_t rows = tensor.Shape()[0];
    const int64_t cols = tensor.Shape()[1];
    const bool valid_down =
        (input_idx == 2 && rows >= 1024 && ((rows / 4) % 16) == 0 &&
         (((rows % 1280) == 0 && cols == 320) || ((rows % 1024) == 0 && cols == 256)));
    const bool valid_up =
        (input_idx == 3 && cols >= 1024 && ((cols / 4) % 16) == 0 &&
         ((rows == 320 && (cols % 1280) == 0) || (rows == 256 && (cols % 1024) == 0)));
    if (!valid_down && !valid_up) {
      return Status::OK();
    }

    using CudaT = typename onnxruntime::cuda::OrtToCudaType<T>::type;
    const size_t q8_bytes = static_cast<size_t>(rows * cols);
    const size_t q8_aligned = (q8_bytes + 255u) & ~size_t{255u};
    const size_t scale_bytes = static_cast<size_t>((rows / 32) * cols) * sizeof(uint16_t);
    auto packed_buf = IAllocator::MakeUniquePtr<uint8_t>(alloc, q8_aligned + scale_bytes, false, nullptr);
    int8_t* dst_q8 = reinterpret_cast<int8_t*>(packed_buf.get());
    void* dst_scale = packed_buf.get() + q8_aligned;

    IAllocatorUniquePtr<uint8_t> d_src_tmp;
    const CudaT* d_src = nullptr;
    if (tensor.Location().device.Type() == OrtDevice::GPU) {
      d_src = reinterpret_cast<const CudaT*>(tensor.Data<T>());
    } else {
      d_src_tmp = IAllocator::MakeUniquePtr<uint8_t>(alloc, tensor.SizeInBytes(), false, nullptr);
      CUDA_RETURN_IF_ERROR(cudaMemcpy(d_src_tmp.get(), tensor.DataRaw(), tensor.SizeInBytes(), cudaMemcpyHostToDevice));
      d_src = reinterpret_cast<const CudaT*>(d_src_tmp.get());
    }
    ORT_RETURN_IF_ERROR(QuantizeHyperConnectionHc8AlongRows<CudaT>(
        cudaStreamLegacy, d_src, rows, cols, dst_q8, dst_scale));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(cudaStreamLegacy));

    if (input_idx == 2) {
      if (enable_hc8_w8a8_down_prefill_ && (GetDeviceProp().major >= 12 ||
                                            (GetDeviceProp().major == 8 && GetDeviceProp().minor == 9))) {
        ORT_RETURN_IF_ERROR(CheckQ8PrefillWeightRange<T>(dst_scale, static_cast<size_t>(rows / 32),
                                                         static_cast<size_t>(cols), enable_hc8_w8a8_down_prefill_));
      }
      down_hc8_buf_ = std::move(packed_buf);
      down_q8_ = dst_q8;
      down_scale_f16_ = dst_scale;
      down_k_ = rows;
      down_rank_ = cols;
    } else {
      up_hc8_buf_ = std::move(packed_buf);
      up_q8_ = dst_q8;
      up_scale_f16_ = dst_scale;
      up_rank_ = rows;
      up_k_ = cols;
    }
    is_packed = true;
    return Status::OK();
  }
}

template <typename T>
Status HyperConnectionLowRankMix<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename onnxruntime::cuda::OrtToCudaType<T>::type;

  if constexpr (std::is_same_v<T, BFloat16>) {
    ORT_RETURN_IF_NOT(GetDeviceProp().major >= 8,
                      "HyperConnectionLowRankMix with BFloat16 requires CUDA compute capability 8.0 or higher");
  }

  // A weight that PrePack packed as hc8 is no longer an input of the kernel: its initializer was released.
  const Tensor* streams = context->Input<Tensor>(0);
  const Tensor* norm_scale = context->Input<Tensor>(1);
  const Tensor* down_weight = down_q8_ != nullptr ? nullptr : context->Input<Tensor>(2);
  const Tensor* up_weight = up_q8_ != nullptr ? nullptr : context->Input<Tensor>(3);
  const Tensor* inject_weight = context->Input<Tensor>(4);
  const Tensor* prev_block_output = context->Input<Tensor>(5);
  const Tensor* prev_post_gate = context->Input<Tensor>(6);

  if (decode_l2_prefetch::Active()) {
    // The down then up matrices, in the order the kernels read them; the keys tell the two apart. The prefetch keeps
    // the addresses for later decode steps: the kernel's packed buffers or constant weights only.
    auto note = [&](const void* key, const int8_t* q8, int64_t rows, int64_t cols, const Tensor* fallback,
                    bool fallback_is_constant) {
      if (q8 != nullptr) {
        const size_t q8_bytes = (static_cast<size_t>(rows * cols) + 255u) & ~size_t{255u};
        decode_l2_prefetch::NoteWeights(GetSessionKey(), key, q8,
                                        q8_bytes + static_cast<size_t>((rows / 32) * cols) * sizeof(uint16_t));
      } else if (fallback != nullptr && fallback_is_constant && fallback->Location().device.Type() == OrtDevice::GPU) {
        decode_l2_prefetch::NoteWeights(GetSessionKey(), key, fallback->DataRaw(), fallback->SizeInBytes());
      }
    };
    note(&down_q8_, down_q8_, down_k_, down_rank_, down_weight, down_weight_is_constant_);
    note(&up_q8_, up_q8_, up_rank_, up_k_, up_weight, up_weight_is_constant_);
  }

  hyper_connection::StreamShape params;
  ORT_RETURN_IF_ERROR(hyper_connection::ResolveStreamShape(streams->Shape(), num_branches_, params));
  ORT_RETURN_IF_NOT(params.branches <= std::numeric_limits<int>::max() &&
                        params.hidden <= std::numeric_limits<int>::max() / params.branches,
                    "branch or hidden dimension is too large for CUDA");
  const int64_t branches = params.branches;
  const int64_t hidden = params.hidden;
  const int64_t features = branches * hidden;

  ORT_RETURN_IF_NOT(norm_scale->Shape().Size() == features && norm_scale->Shape().NumDimensions() == 1,
                    "norm_scale must have shape (num_branches * hidden)");
  int64_t rank = 0;
  if (down_q8_ != nullptr) {
    ORT_RETURN_IF_NOT(down_k_ == features, "prepacked down_weight must have shape (num_branches * hidden, rank)");
    rank = down_rank_;
  } else {
    ORT_RETURN_IF_NOT(down_weight != nullptr && down_weight->Shape().NumDimensions() == 2 &&
                          down_weight->Shape()[0] == features,
                      "down_weight must have shape (num_branches * hidden, rank)");
    rank = down_weight->Shape()[1];
  }
  ORT_RETURN_IF_NOT(rank > 0 && rank <= std::numeric_limits<int>::max(), "rank must be positive");
  if (up_q8_ != nullptr) {
    ORT_RETURN_IF_NOT(up_rank_ == rank && up_k_ == features,
                      "prepacked up_weight must have shape (rank, num_branches * hidden)");
  } else {
    ORT_RETURN_IF_NOT(up_weight != nullptr && up_weight->Shape().NumDimensions() == 2 &&
                          up_weight->Shape()[0] == rank && up_weight->Shape()[1] == features,
                      "up_weight must have shape (rank, num_branches * hidden)");
  }
  ORT_RETURN_IF_NOT(inject_weight->Shape().NumDimensions() == 2 && inject_weight->Shape()[0] == features &&
                        inject_weight->Shape()[1] == branches,
                    "inject_weight must have shape (num_branches * hidden, num_branches)");
  ORT_RETURN_IF_NOT((prev_block_output == nullptr) == (prev_post_gate == nullptr),
                    "prev_block_output and prev_post_gate must be provided together");

  const bool has_prologue = prev_block_output != nullptr;
  if (has_prologue) {
    const auto& dims = streams->Shape().GetDims();
    TensorShapeVector expected_output(dims.begin(), dims.begin() + params.prefix_rank);
    expected_output.push_back(hidden);
    TensorShapeVector expected_gate(dims.begin(), dims.begin() + params.prefix_rank);
    expected_gate.push_back(branches);
    ORT_RETURN_IF_NOT(prev_block_output->Shape() == TensorShape(expected_output),
                      "prev_block_output must have shape (..., hidden)");
    ORT_RETURN_IF_NOT(prev_post_gate->Shape() == TensorShape(expected_gate),
                      "prev_post_gate must have shape (..., num_branches)");
  }

  Tensor* pre_output = context->Output(0, TensorShape(params.reduced_shape));
  TensorShapeVector gate_shape(params.reduced_shape.begin(), params.reduced_shape.end() - 1);
  gate_shape.push_back(branches);
  Tensor* post_gate = context->Output(1, TensorShape(gate_shape));
  Tensor* streams_out = context->Output(2, streams->Shape());

  if (params.rows == 0) {
    return Status::OK();
  }

  HyperConnectionLowRankMixConfig config;
  config.rows = params.rows;
  config.branches = static_cast<int>(branches);
  config.hidden = static_cast<int>(hidden);
  config.rank = static_cast<int>(rank);
  config.epsilon = epsilon_;
  config.reduction_scale = reduction_scale_;
  config.silu_alpha = silu_alpha_;
  config.gate_div = gate_div_;
  config.gate_mul = gate_mul_;
  config.require_tc8 = ParseEnvironmentVariableWithDefault<int>("ORT_TEST_ONLY_HC_REQUIRE_TC8", 0) != 0;
  config.require_hc8_cluster =
      ParseEnvironmentVariableWithDefault<int>("ORT_TEST_ONLY_HC_REQUIRE_HC8_CLUSTER", 0) != 0;
  config.require_hc8_split =
      ParseEnvironmentVariableWithDefault<int>("ORT_TEST_ONLY_HC_REQUIRE_HC8_SPLIT", 0) != 0;
  config.hc8_noncluster = hc8_noncluster_;

  IAllocatorUniquePtr<T> streams_scratch;
  HyperConnectionLowRankMixTensors<CudaT> tensors;
  tensors.streams = reinterpret_cast<const CudaT*>(streams->Data<T>());
  tensors.norm_scale = reinterpret_cast<const CudaT*>(norm_scale->Data<T>());
  tensors.down_weight = down_weight != nullptr ? reinterpret_cast<const CudaT*>(down_weight->Data<T>()) : nullptr;
  tensors.up_weight = up_weight != nullptr ? reinterpret_cast<const CudaT*>(up_weight->Data<T>()) : nullptr;
  tensors.down_q8 = down_q8_;
  tensors.down_scale_f16 = down_scale_f16_;
  tensors.up_q8 = up_q8_;
  tensors.up_scale_f16 = up_scale_f16_;
  tensors.inject_weight = reinterpret_cast<const CudaT*>(inject_weight->Data<T>());
  if (has_prologue) {
    tensors.prev_block_output = reinterpret_cast<const CudaT*>(prev_block_output->Data<T>());
    tensors.prev_post_gate = reinterpret_cast<const CudaT*>(prev_post_gate->Data<T>());
    if (streams_out != nullptr) {
      tensors.streams_out = reinterpret_cast<CudaT*>(streams_out->MutableData<T>());
    }
  } else if (streams_out != nullptr) {
    // Without a prologue the streams pass through unchanged.
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(streams_out->MutableDataRaw(), streams->DataRaw(),
                                         streams->SizeInBytes(), cudaMemcpyDeviceToDevice, Stream(context)));
  }
  tensors.pre_output = reinterpret_cast<CudaT*>(pre_output->MutableData<T>());
  tensors.post_gate = reinterpret_cast<CudaT*>(post_gate->MutableData<T>());

  // The fused kernels use 16-byte vector accesses on every tensor.
  auto aligned16 = [](const void* ptr) { return ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
  const bool aligned = aligned16(tensors.streams) && aligned16(tensors.norm_scale) &&
                       aligned16(tensors.down_weight) && aligned16(tensors.up_weight) &&
                       aligned16(tensors.down_q8) && aligned16(tensors.down_scale_f16) &&
                       aligned16(tensors.up_q8) && aligned16(tensors.up_scale_f16) &&
                       aligned16(tensors.inject_weight) && aligned16(tensors.prev_block_output) &&
                       aligned16(tensors.streams_out);

  const auto& device_prop = GetDeviceProp();
  // With prepacked hc8 weights the 16-bit weights are gone, so the fused path must run both matrices as hc8.
  const bool has_hc8 = tensors.down_q8 != nullptr || tensors.up_q8 != nullptr;
  const bool fused_weights_ok =
      !has_hc8 || (tensors.down_q8 != nullptr && tensors.up_q8 != nullptr &&
                   CanUseFusedHyperConnectionLowRankMixHc8(config));
  bool use_split_hc8 = false;
  if constexpr (std::is_same_v<T, BFloat16>) {
    if (aligned && has_hc8 && fused_weights_ok && CanUseFusedHyperConnectionLowRankMix<CudaT>(device_prop, config)) {
      use_split_hc8 = CanUseHyperConnectionLowRankMixSplitHc8(
          device_prop, config, tensors);
    }
  }
  if (aligned && fused_weights_ok && CanUseFusedHyperConnectionLowRankMix<CudaT>(device_prop, config)) {
    if (has_prologue && tensors.streams_out == nullptr && !use_split_hc8) {
      // HcUpPreKernel reads the post-mixed streams written by HcDownKernel; allocate scratch only for the fused path.
      streams_scratch = GetScratchBuffer<T>(static_cast<size_t>(params.rows * features), GetComputeStream(context));
      tensors.streams_out = reinterpret_cast<CudaT*>(streams_scratch.get());
    }
    auto scratch = GetScratchBuffer<float>(
        HyperConnectionLowRankMixFusedScratchElements(config, use_split_hc8),
        GetComputeStream(context));
    return LaunchHyperConnectionLowRankMixFused<CudaT>(device_prop, Stream(context), config, tensors,
                                                       scratch.get(), weights_are_constant_);
  }

  ORT_RETURN_IF(config.require_hc8_cluster,
                "ORT_TEST_ONLY_HC_REQUIRE_HC8_CLUSTER=1 but the call takes the unfused path");
  ORT_RETURN_IF(config.require_hc8_split,
                "ORT_TEST_ONLY_HC_REQUIRE_HC8_SPLIT=1 but the call takes the unfused path");

  const size_t rows = static_cast<size_t>(params.rows);

#if defined(COMPILE_HOPPER_TMA_GEMMS)
  if constexpr (std::is_same_v<T, BFloat16>) {
    if (enable_lazy_norm_ && aligned && aligned16(tensors.pre_output) && aligned16(tensors.post_gate) &&
        tensors.down_q8 != nullptr && tensors.up_q8 != nullptr &&
        HyperConnectionLazyNormInRange(config, norm_scale_amax_, inject_column_squares_) &&
        CanUseHyperConnectionLazyNorm(device_prop, config)) {
      constexpr const char* kReceipt = "HyperConnectionLowRankMix: using the SM 9.0 lazy RMSNorm prefill kernels";
#ifdef BUILD_CUDA_EP_AS_PLUGIN
      // The plugin's LOGS_DEFAULT keeps the severity that the default logger had when the library was registered.
      const auto logger = context->GetLogger();
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, kReceipt);
#else
      LOGS(context->Logger(), VERBOSE) << kReceipt;
#endif
      if (has_prologue && tensors.streams_out == nullptr) {
        // The up kernel reads the post-mixed streams back.
        streams_scratch = GetScratchBuffer<T>(rows * static_cast<size_t>(features), GetComputeStream(context));
        tensors.streams_out = reinterpret_cast<CudaT*>(streams_scratch.get());
      }
      auto lazy_scratch =
          GetScratchBuffer<uint8_t>(HyperConnectionLazyNormScratchBytes(config), GetComputeStream(context));
      return CUDA_CALL(
          LaunchHyperConnectionLazyNorm(device_prop, Stream(context), config, tensors, lazy_scratch.get()));
    }
  }
#endif

  // Fused INT8 TC (m16n8k32) hc8 up + PreMix + InjectPostGate (and SM120+ W8A8 INT8 TC hc8 down):
  // avoids dequantizing down_q8/up_q8, eliminates the [rows, 4*H] up DRAM round-trip, and is 100% deterministic.
  if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    // The fused kernel also stores pre_output through half2/bfloat162, so it needs 4-byte alignment.
    const bool pre_output_aligned = reinterpret_cast<uintptr_t>(tensors.pre_output) % 4 == 0;
    // Its grid has one y block per 64 rows, bounded by the device's grid-y limit.
    const bool rows_fit_grid = (static_cast<int64_t>(rows) + 63) / 64 <= device_prop.maxGridSize[1];
    const bool can_fuse_up = enable_hc8_fused_up_ &&
                             device_prop.major >= 8 &&
                             rows >= 64 && rows_fit_grid && branches == 4 && (hidden == 2048 || hidden == 2560) &&
                             rank > 0 && rank <= 256 && (rank % 32) == 0 &&
                             tensors.up_q8 != nullptr && aligned && pre_output_aligned &&
                             HyperConnectionFusedHc8UpKernelImageReady();
    if (can_fuse_up) {
      const bool can_w8a8_down = enable_hc8_w8a8_down_prefill_ &&
                                 (device_prop.major >= 12 || (device_prop.major == 8 && device_prop.minor == 9)) &&
                                 rows >= 256 && tensors.down_q8 != nullptr && (features % 32) == 0 &&
                                 (rank % 32) == 0;
      if (can_w8a8_down) {
        const size_t w8a8_bytes = HyperConnectionLowRankMixFusedHc8W8A8ScratchBytes(config);
        auto w8a8_scratch = GetScratchBuffer<uint8_t>(w8a8_bytes, GetComputeStream(context));
        return LaunchHyperConnectionLowRankMixFusedHc8W8A8<CudaT>(
            GetCublasHandle(context), Stream(context), config, tensors, w8a8_scratch.get());
      }
      auto hn = GetScratchBuffer<T>(rows * static_cast<size_t>(features), GetComputeStream(context));
      auto down = GetScratchBuffer<T>(rows * static_cast<size_t>(rank), GetComputeStream(context));
      IAllocatorUniquePtr<T> dequant_down;
      if (tensors.down_q8 != nullptr) {
        dequant_down = GetScratchBuffer<T>(static_cast<size_t>(features * rank), GetComputeStream(context));
        ORT_RETURN_IF_ERROR(DequantizeHyperConnectionHc8AlongRows<CudaT>(
            Stream(context), tensors.down_q8, tensors.down_scale_f16, features, rank,
            reinterpret_cast<CudaT*>(dequant_down.get())));
        tensors.down_weight = reinterpret_cast<const CudaT*>(dequant_down.get());
      }
      // Run Norm + Down GEMM + ScaledSilu via the unfused prefix (up == nullptr signals fused up path).
      ORT_RETURN_IF_ERROR(LaunchHyperConnectionLowRankMixUnfused<CudaT>(
          GetCublasHandle(context), Stream(context), config, tensors, reinterpret_cast<CudaT*>(hn.get()),
          reinterpret_cast<CudaT*>(down.get()), nullptr));
      const size_t fused_bytes = HyperConnectionLowRankMixFusedHc8UpScratchBytes(config);
      auto fused_scratch = GetScratchBuffer<uint8_t>(fused_bytes, GetComputeStream(context));
      return LaunchHyperConnectionLowRankMixFusedHc8Up<CudaT>(
          Stream(context), config, tensors, reinterpret_cast<const CudaT*>(hn.get()),
          reinterpret_cast<const CudaT*>(down.get()), fused_scratch.get());
    }
  }

  auto hn = GetScratchBuffer<T>(rows * static_cast<size_t>(features), GetComputeStream(context));
  auto down = GetScratchBuffer<T>(rows * static_cast<size_t>(rank), GetComputeStream(context));
  IAllocatorUniquePtr<T> dequant_down;
  if (tensors.down_q8 != nullptr) {
    dequant_down = GetScratchBuffer<T>(static_cast<size_t>(features * rank), GetComputeStream(context));
    ORT_RETURN_IF_ERROR(DequantizeHyperConnectionHc8AlongRows<CudaT>(
        Stream(context), tensors.down_q8, tensors.down_scale_f16, features, rank,
        reinterpret_cast<CudaT*>(dequant_down.get())));
    tensors.down_weight = reinterpret_cast<const CudaT*>(dequant_down.get());
  }

  auto up = GetScratchBuffer<T>(rows * static_cast<size_t>(features), GetComputeStream(context));
  IAllocatorUniquePtr<T> dequant_up;
  if (tensors.up_q8 != nullptr) {
    dequant_up = GetScratchBuffer<T>(static_cast<size_t>(rank * features), GetComputeStream(context));
    ORT_RETURN_IF_ERROR(DequantizeHyperConnectionHc8AlongRows<CudaT>(
        Stream(context), tensors.up_q8, tensors.up_scale_f16, rank, features,
        reinterpret_cast<CudaT*>(dequant_up.get())));
    tensors.up_weight = reinterpret_cast<const CudaT*>(dequant_up.get());
  }
  return LaunchHyperConnectionLowRankMixUnfused<CudaT>(
      GetCublasHandle(context), Stream(context), config, tensors, reinterpret_cast<CudaT*>(hn.get()),
      reinterpret_cast<CudaT*>(down.get()), reinterpret_cast<CudaT*>(up.get()));
}

template class HyperConnectionLowRankMix<float>;
template class HyperConnectionLowRankMix<MLFloat16>;
template class HyperConnectionLowRankMix<BFloat16>;

}  // namespace onnxruntime::contrib::cuda
