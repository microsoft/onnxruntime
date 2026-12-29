// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Bridge between the gtest code and the RouterGateUpProj kernels. gtest pulls in re2.h, which nvcc cannot compile,
// so the CUDA side lives in router_gate_up_proj_kernel_testcu.cu and must not include gtest.

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace onnxruntime::test::router_gate_up_proj {

// Empty when the fused kernels can run on the current device, otherwise the reason to skip.
std::string TileParitySkipReason(bool bf16);
std::string ProgrammaticDependentLaunchSkipReason();

struct TileOutputs {
  std::vector<uint16_t> router;
  std::vector<uint16_t> activated;
};

struct TileParityOutputs {
  TileOutputs wide;
  TileOutputs narrow;
};

// Runs the wide and narrow tile kernels on the same inputs: index 0 uses dense weights, index 1 the Q8 shared expert.
std::array<TileParityOutputs, 2> RunTileParity(bool bf16);

// Runs an activation producer followed by the narrow tile kernel through the production launcher and returns the
// router and activated outputs, packed together.
std::vector<uint16_t> RunNarrowTileAfterProducer(bool use_pdl);

uint16_t BFloat16Bits(float value);

}  // namespace onnxruntime::test::router_gate_up_proj
