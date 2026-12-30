// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <filesystem>
#include <string>

namespace ONNX_NAMESPACE {
class TensorProto;
}

namespace onnxruntime {

class Node;
class Path;
class Graph;

namespace QDQ {

constexpr const char* QOpName = "QuantizeLinear";
constexpr const char* DQOpName = "DequantizeLinear";

constexpr int64_t kMatMulNBitsMinBlockSize = 16;
constexpr int64_t kMatMulNBitsMaxBlockSize = 256;

constexpr bool IsValidMatMulNBitsBlockSize(int64_t block_size) {
  return block_size >= kMatMulNBitsMinBlockSize &&
         block_size <= kMatMulNBitsMaxBlockSize &&
         (block_size & (block_size - 1)) == 0;
}

// Authored blockwise DQ block sizes above kMatMulNBitsMaxBlockSize are only fused for the CPU EP, whose
// MatMulNBits kernel executes them as kMatMulNBitsMaxBlockSize sub-blocks. 2-bit weights are excluded.
constexpr bool IsValidCpuLargeMatMulNBitsBlockSize(int64_t block_size, int64_t bits) {
  return block_size > kMatMulNBitsMaxBlockSize &&
         (block_size & (block_size - 1)) == 0 &&
         (bits == 4 || bits == 8);
}

// Compute the effective block_size for per-tensor/per-channel DQ nodes that lack a block_size attribute.
// session_block_size: 0 = default (32), positive = explicit, -1 = min-padding heuristic.
inline int64_t ComputeMatMulNBitsEffectiveBlockSize(int64_t session_block_size, int64_t K) {
  if (session_block_size > 0) {
    return session_block_size;
  }

  if (session_block_size == -1) {
    // Heuristic: largest supported power-of-two that minimizes padding.
    // We want ceil(K / B) * B - K to be minimized (least wasted padding).
    int64_t best_bs = kMatMulNBitsMinBlockSize;
    int64_t best_padding = (((K + (kMatMulNBitsMinBlockSize - 1)) /
                             kMatMulNBitsMinBlockSize) *
                            kMatMulNBitsMinBlockSize) -
                           K;
    for (int64_t bs = kMatMulNBitsMinBlockSize * 2;
         bs <= std::min(K, kMatMulNBitsMaxBlockSize);
         bs *= 2) {
      int64_t padding = (((K + bs - 1) / bs) * bs) - K;
      if (padding <= best_padding) {
        best_padding = padding;
        best_bs = bs;
      }
    }
    return best_bs;
  }

  // Default (session_block_size == 0): use 32.
  return 32;
}

enum InputIndex : int {
  INPUT_ID = 0,
  SCALE_ID = 1,
  ZERO_POINT_ID = 2,
  TOTAL_COUNT = 3,
};

using GetConstantInitializerFn = std::function<const ONNX_NAMESPACE::TensorProto*(const std::string&)>;

// Check if Q/DQ pair is supported in extended level QDQ transformers. It requires:
// 1. Q/DQ doesn't have optional input.
// 2. scale and zero point is constant scalar
// 3. Q and DQ have same scale and zero point
bool IsQDQPairSupported(
    const Graph& graph,
    const Node& q_node, const Node& dq_node,
    const GetConstantInitializerFn& get_const_initializer,
    const std::filesystem::path& model_path,
    bool check_op_type = true);

// Check if a DQ -> Q sequence represents a conversion in quantization data type.
// Example of uint8 to uint16:
//     Dequantize (uint8 to float) -> Quantize (float to uint16)
// Requires:
// 1. Q/DQ doesn't have optional input.
// 2. scale and zero-point are constant scalars.
// 3. Q and DQ have the same scale *type* and different zero-point *types*.
bool IsDQQConversion(
    const Graph& graph,
    const Node& dq_node, const Node& q_node,
    const GetConstantInitializerFn& get_const_initializer,
    const std::filesystem::path& model_path);

// Check if DQ is supported in extended level QDQ transformers. It requires:
// 1. DQ doesn't have optional input.
// 2. scale and zero point is constant scalar
bool IsDQSupported(const Node& dq_node, const GetConstantInitializerFn& get_const_initializer);

// Check if Q or DQ node's scale and zero point inputs are constant scalars.
// If the zero point input does not exist, it is assumed to have a default scalar value.
// `zero_point_exists` will indicate if it does exist.
bool QOrDQNodeHasConstantScalarScaleAndZeroPoint(
    const Node& q_or_dq_node,
    const GetConstantInitializerFn& get_const_initializer,
    bool& zero_point_exists);

// Checks that the y_scale/x_scale input to the QuantizeLinear/DequantizeLinear node is a positive scalar.
bool IsQOrDQScalePositiveConstantScalar(const Graph& graph,
                                        const Node& q_or_dq_node, const GetConstantInitializerFn& get_const_initializer,
                                        const std::filesystem::path& model_path);

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
// Check Q node op type, version, and domain.
bool MatchQNode(const Node& node);

// Check DQ node op type, version, and domain.
bool MatchDQNode(const Node& node);
#endif  // !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)

// Check if an clip node is made redundant by Q node.
bool IsClipMadeRedundantByQ(const Graph& graph, const Node& clip_node, const Node& q_node);

}  // namespace QDQ
}  // namespace onnxruntime
