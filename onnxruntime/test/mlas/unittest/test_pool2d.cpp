// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test_pool2d.h"
#include "test_pool2d_fixture.h"

static size_t Pool2dRegistLongExecute() {
  size_t count = 0;
  count += MlasLongExecuteTests<MlasPool2DTest<MlasMaximumPooling, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasPool2DTest<MlasAveragePoolingExcludePad, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasPool2DTest<MlasAveragePoolingIncludePad, false>>::RegisterLongExecute();
  if (GetMlasThreadPool() != nullptr) {
    count += MlasLongExecuteTests<MlasPool2DTest<MlasMaximumPooling, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasPool2DTest<MlasAveragePoolingExcludePad, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasPool2DTest<MlasAveragePoolingIncludePad, true>>::RegisterLongExecute();
  }
  return count;
}

static size_t Pool2dRegistShortExecute() {
  size_t count = 0;
  count += Pooling2dShortExecuteTest<MlasPool2DTest<MlasMaximumPooling, false>>::RegisterShortExecuteTests();
  count += Pooling2dShortExecuteTest<MlasPool2DTest<MlasAveragePoolingExcludePad, false>>::RegisterShortExecuteTests();
  count += Pooling2dShortExecuteTest<MlasPool2DTest<MlasAveragePoolingIncludePad, false>>::RegisterShortExecuteTests();
  if (GetMlasThreadPool() != nullptr) {
    count += Pooling2dShortExecuteTest<MlasPool2DTest<MlasMaximumPooling, true>>::RegisterShortExecuteTests();
    count += Pooling2dShortExecuteTest<MlasPool2DTest<MlasAveragePoolingExcludePad, true>>::RegisterShortExecuteTests();
    count += Pooling2dShortExecuteTest<MlasPool2DTest<MlasAveragePoolingIncludePad, true>>::RegisterShortExecuteTests();
  }
  return count;
}

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  return is_short_execute ? Pool2dRegistShortExecute() : Pool2dRegistLongExecute();
});

TEST(MlasPool2D, AllNegativeInfinityAndEmptyWindows) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float lowest = std::numeric_limits<float>::lowest();

  // Global 2D paths: 1x1 (scalar tail), 2x2 (vector), 5x5 (vector + scalar tail).
  for (int64_t k : {int64_t(1), int64_t(2), int64_t(5)}) {
    const int64_t input_shape[] = {1, 1, k, k};
    const int64_t output_shape[] = {1, 1, 1, 1};
    const int64_t kernel[] = {k, k};
    const int64_t pads[] = {0, 0, 0, 0};
    const int64_t stride[] = {1, 1};
    std::vector<float> input(static_cast<size_t>(k * k), neg_inf);
    float output[] = {0.0f};
    MlasPool(MlasMaximumPooling, 2, input_shape, kernel, pads, stride,
             output_shape, input.data(), output, nullptr);
    EXPECT_EQ(0, std::memcmp(&neg_inf, output, sizeof(float))) << "k=" << k;
  }

  // Vector 2D path with padding.
  {
    const int64_t input_shape[] = {1, 1, 4, 6};
    const int64_t output_shape[] = {1, 1, 5, 7};
    const int64_t kernel[] = {2, 2};
    const int64_t pads[] = {1, 1, 1, 1};
    const int64_t stride[] = {1, 1};
    std::vector<float> input(24, neg_inf);
    std::vector<float> output(35, 0.0f);
    MlasPool(MlasMaximumPooling, 2, input_shape, kernel, pads, stride,
             output_shape, input.data(), output.data(), nullptr);
    for (size_t i = 0; i < output.size(); i++) {
      EXPECT_EQ(0, std::memcmp(&neg_inf, &output[i], sizeof(float))) << "i=" << i;
    }
  }

  // Generic 2D path (stride > 2) with empty padded windows and valid all--inf windows.
  {
    const int64_t input_shape[] = {1, 1, 2, 2};
    const int64_t output_shape[] = {1, 1, 2, 2};
    const int64_t kernel[] = {2, 2};
    const int64_t pads[] = {2, 2, 3, 3};
    const int64_t stride[] = {3, 3};
    std::vector<float> input(4, neg_inf);
    std::vector<float> output(4, 0.0f);
    MlasPool(MlasMaximumPooling, 2, input_shape, kernel, pads, stride,
             output_shape, input.data(), output.data(), nullptr);
    // (ph=0,pw=0): ih=[-2,0) empty; (ph=0,pw=1): ih=[-2,0) empty;
    // (ph=1,pw=0): iw=[-2,0) empty; (ph=1,pw=1): ih=[1,2), iw=[1,2) non-empty all--inf.
    EXPECT_EQ(0, std::memcmp(&lowest, &output[0], sizeof(float)));
    EXPECT_EQ(0, std::memcmp(&lowest, &output[1], sizeof(float)));
    EXPECT_EQ(0, std::memcmp(&lowest, &output[2], sizeof(float)));
    EXPECT_EQ(0, std::memcmp(&neg_inf, &output[3], sizeof(float)));
  }
}
