// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <string_view>

#include "contrib_ops/cuda/llm/nv_infer_datatype.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace qmoe {

// How a call multiplies its expert weights with the grouped GEMMs.
struct GroupedGemmRoute {
  std::string_view quant_type;  // attribute of the node
  int64_t weight_bits = 0;      // attribute of the node, for quant_type "int"
  bool is_fp16 = false;         // FP16 activations, else BF16
  bool native_fp4 = false;      // "fp4" and "nvfp4": the native FP4 runner takes the call, not the dense one
  bool fp4_sm80 = false;        // "fp4": the SM80 grouped GEMM takes the call
  bool dequantized = false;     // other types: the weights are dequantized to the activation type
};

struct GemmTypes {
  onnxruntime::llm::nvinfer::DataType activation;
  onnxruntime::llm::nvinfer::DataType weight;
};

// The types that FC1 and FC2 are profiled with. The tactic profiler sizes its buffers by them, so they have to describe
// what the kernels of the route read.
inline GemmTypes ProfiledGemmTypes(const GroupedGemmRoute& route) {
  using onnxruntime::llm::nvinfer::DataType;
  const DataType activation = route.is_fp16 ? DataType::kHALF : DataType::kBF16;
  if (route.quant_type == "nvfp4") {
    // The native runner multiplies NVFP4 activations. As an FP16/BF16 problem the profiler would size the block scales
    // for the 32-value blocks of MXFP4, and the NVFP4 kernels (16-value blocks) read past its workspace.
    return route.native_fp4 ? GemmTypes{DataType::kFP4, DataType::kFP4} : GemmTypes{activation, activation};
  }
  if (route.quant_type == "fp4") {
    // The SM80 GEMM reads its e2m1 weights with the scratch and scale layout of INT4-groupwise (4-bit weights, scales of
    // the activation type), not with the TMA block scales of FP4. The launched kernel is still the e2m1 one, and the
    // profiler discards the tile shapes that fail can_implement.
    if (route.fp4_sm80) {
      return {activation, DataType::kINT4};
    }
    return {activation, route.native_fp4 ? DataType::kFP4 : activation};
  }
  if (route.dequantized) {
    return {activation, activation};
  }
  if (route.quant_type == "wfp4afp8") {
    return {DataType::kFP8, DataType::kFP4};
  }
  if (route.quant_type == "fp8") {
    return {activation, DataType::kFP8};
  }
  return {activation, route.weight_bits == 4 ? DataType::kINT4 : DataType::kINT8};
}

}  // namespace qmoe
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
