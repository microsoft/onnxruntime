// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "contrib_ops/cuda/llm/moe_gemm/moe_nvfp4_prefill.h"
#include "core/common/common.h"

namespace onnxruntime::test {
namespace {

namespace fused = llm::kernels::moe_nvfp4_prefill;

constexpr int kHidden = 2048;
constexpr int kInter = 512;

}  // namespace

// A build can lack the kernels for the SM 12.x device that it runs on: sm_120a code, for example, does not run on SM 12.1.
TEST(MoeNvfp4PrefillTest, IsSupportedOnlyWithAnImageForTheDevice) {
  for (const int sm : {120, 121}) {
    EXPECT_TRUE(fused::IsSupported(sm, /*has_image=*/true, /*num_rows=*/64, kHidden, kInter, /*num_experts=*/256,
                                   /*top_k=*/8));
    EXPECT_FALSE(fused::IsSupported(sm, /*has_image=*/false, /*num_rows=*/64, kHidden, kInter, /*num_experts=*/256,
                                    /*top_k=*/8));
  }
}

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
// QMoE takes the fused kernels if CanLaunch agrees, so its answer has to be what a launch would show. This holds on every
// device: a build without code for it must say no, even if the caller claims that the device is SM 12.x.
TEST(MoeNvfp4PrefillTest, CanLaunchTellsWhetherALaunchWorks) {
  constexpr size_t kMiB = size_t{1} << 20;
  uint8_t* memory = nullptr;
  ASSERT_EQ(cudaMalloc(&memory, 4 * kMiB), cudaSuccess);
  const std::unique_ptr<uint8_t, cudaError_t (*)(uint8_t*)> owner(memory, [](uint8_t* p) { return cudaFree(p); });
  ASSERT_EQ(cudaMemset(memory, 0, 4 * kMiB), cudaSuccess);
  uint8_t* const zeros = memory;  // 1 MiB: the weights of FC1 are the largest input
  int64_t* const expert_first_route = reinterpret_cast<int64_t*>(memory + kMiB);
  const int64_t one_route[] = {0, 1};
  ASSERT_EQ(cudaMemcpy(expert_first_route, one_route, sizeof(one_route), cudaMemcpyHostToDevice), cudaSuccess);

  fused::Params params;
  params.input = zeros;
  params.fc1_weights = params.fc1_scales = params.fc2_weights = params.fc2_scales = zeros;
  params.fc1_global_scales = params.fc2_global_scales = reinterpret_cast<const float*>(zeros);
  params.expert_first_route = expert_first_route;
  params.permuted_row_to_unpermuted_row = reinterpret_cast<const int*>(zeros);
  params.expert_output = memory + 2 * kMiB;
  params.num_rows = params.num_experts = params.top_k = 1;
  params.hidden_size = kHidden;
  params.inter_size = kInter;
  uint8_t* const workspace = memory + 3 * kMiB;
  ASSERT_LE(fused::GetWorkspaceSize(1, kHidden, 1, 1), kMiB);

  for (const bool is_fp16 : {false, true}) {
    params.is_fp16 = is_fp16;
    for (const int sm : {120, 121}) {
      SCOPED_TRACE(MakeString("is_fp16=", is_fp16, " sm=", sm));
      if (fused::CanLaunch(sm, is_fp16, 1, kHidden, kInter, 1, 1)) {
        EXPECT_NO_THROW(fused::Launch(params, workspace, /*stream=*/nullptr));
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      } else {
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "the next kernel would report an error that the check left behind";
        EXPECT_THROW(fused::Launch(params, workspace, /*stream=*/nullptr), OnnxRuntimeException);
        static_cast<void>(cudaGetLastError());
      }
    }
  }
}
#endif

}  // namespace onnxruntime::test
