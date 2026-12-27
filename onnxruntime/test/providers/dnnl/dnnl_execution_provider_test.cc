// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// #include "core/providers/dnnl/dnnl_execution_provider.h"
#include <numeric>

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
TEST(DNNLExecutionProviderTest, MetadataTest) {
#if 0  // With DNNL as a DLL this can't be tested here TODO(pranav)
  DNNLExecutionProviderInfo info;
  info.create_arena = false;
  auto provider = std::make_unique<DNNLExecutionProvider>(info);
  EXPECT_TRUE(provider != nullptr);
  ASSERT_STREQ(provider->GetAllocator(OrtMemTypeCPUOutput)->Info().name, "DnnlCpu");
#endif
}

#ifdef USE_DNNL
// With stride > kernel the input can be larger than what the windows span. auto_pad=SAME_* must then use no padding,
// not a negative amount.
TEST(DNNLExecutionProviderTest, PoolSameAutoPadWithStrideLargerThanKernel) {
  auto run = [](const char* op, const char* auto_pad, const std::vector<float>& expected) {
    SCOPED_TRACE(MakeString(op, " ", auto_pad));
    std::vector<float> input(4 * 10);
    std::iota(input.begin(), input.end(), 1.0f);

    OpTester test(op, 11);
    test.AddAttribute("auto_pad", auto_pad);
    test.AddAttribute("kernel_shape", std::vector<int64_t>{3, 1});
    test.AddAttribute("strides", std::vector<int64_t>{2, 5});
    test.AddInput<float>("X", {1, 1, 4, 10}, input);
    test.AddOutput<float>("Y", {1, 1, 2, 2}, expected);

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultDnnlExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  };

  // Keep the required row of padding on the correct side of the input.
  run("MaxPool", "SAME_UPPER", {21.0f, 26.0f, 31.0f, 36.0f});
  run("MaxPool", "SAME_LOWER", {11.0f, 16.0f, 31.0f, 36.0f});
  run("AveragePool", "SAME_UPPER", {11.0f, 16.0f, 26.0f, 31.0f});
  run("AveragePool", "SAME_LOWER", {6.0f, 11.0f, 21.0f, 26.0f});
}
#endif
}  // namespace test
}  // namespace onnxruntime
