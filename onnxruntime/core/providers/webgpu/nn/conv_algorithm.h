// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <string_view>

namespace onnxruntime::webgpu {

enum class ConvAlgorithm {
  SubgroupMatrix,
  Im2ColMatMul,
  MatMul,
  SpatialTiled,
  Conv2dMM,
  Grouped,
  Conv3D,
};

inline constexpr std::array kConvAlgorithms{
    ConvAlgorithm::SubgroupMatrix,
    ConvAlgorithm::Im2ColMatMul,
    ConvAlgorithm::MatMul,
    ConvAlgorithm::SpatialTiled,
    ConvAlgorithm::Conv2dMM,
    ConvAlgorithm::Grouped,
    ConvAlgorithm::Conv3D,
};

constexpr std::string_view ConvAlgorithmName(ConvAlgorithm algorithm) {
  switch (algorithm) {
    case ConvAlgorithm::SubgroupMatrix:
      return "subgroup_matrix";
    case ConvAlgorithm::Im2ColMatMul:
      return "im2col_matmul";
    case ConvAlgorithm::MatMul:
      return "matmul";
    case ConvAlgorithm::SpatialTiled:
      return "spatial_tiled";
    case ConvAlgorithm::Conv2dMM:
      return "conv2d_mm";
    case ConvAlgorithm::Grouped:
      return "grouped";
    case ConvAlgorithm::Conv3D:
      return "conv3d";
  }
  return "unknown";
}

}  // namespace onnxruntime::webgpu
