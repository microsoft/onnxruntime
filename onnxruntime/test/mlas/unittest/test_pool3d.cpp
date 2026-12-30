// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test_pool3d.h"
#include "test_pool3d_fixture.h"

static size_t Pool3dRegistLongExecute() {
  size_t count = 0;
  count += MlasLongExecuteTests<MlasPool3DTest<MlasMaximumPooling, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasPool3DTest<MlasAveragePoolingExcludePad, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasPool3DTest<MlasAveragePoolingIncludePad, false>>::RegisterLongExecute();
  if (GetMlasThreadPool() != nullptr) {
    count += MlasLongExecuteTests<MlasPool3DTest<MlasMaximumPooling, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasPool3DTest<MlasAveragePoolingExcludePad, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasPool3DTest<MlasAveragePoolingIncludePad, true>>::RegisterLongExecute();
  }
  return count;
}

static size_t Pool3dRegistShortExecute() {
  size_t count = 0;
  count += Pooling3dShortExecuteTest<MlasMaximumPooling, false>::RegisterShortExecuteTests();
  count += Pooling3dShortExecuteTest<MlasAveragePoolingExcludePad, false>::RegisterShortExecuteTests();
  count += Pooling3dShortExecuteTest<MlasAveragePoolingIncludePad, false>::RegisterShortExecuteTests();
  if (GetMlasThreadPool() != nullptr) {
    count += Pooling3dShortExecuteTest<MlasMaximumPooling, true>::RegisterShortExecuteTests();
    count += Pooling3dShortExecuteTest<MlasAveragePoolingExcludePad, true>::RegisterShortExecuteTests();
    count += Pooling3dShortExecuteTest<MlasAveragePoolingIncludePad, true>::RegisterShortExecuteTests();
  }
  return count;
}

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  return is_short_execute ? Pool3dRegistShortExecute() : Pool3dRegistLongExecute();
});

TEST(MlasPool3D, AllNegativeInfinityAndEmptyWindows) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float lowest = std::numeric_limits<float>::lowest();

  // Global 3D path.
  {
    const int64_t input_shape[] = {1, 1, 2, 2, 2};
    const int64_t output_shape[] = {1, 1, 1, 1, 1};
    const int64_t kernel[] = {2, 2, 2};
    const int64_t pads[] = {0, 0, 0, 0, 0, 0};
    const int64_t stride[] = {1, 1, 1};
    std::vector<float> input(8, neg_inf);
    float output[] = {0.0f};
    MlasPool(MlasMaximumPooling, 3, input_shape, kernel, pads, stride,
             output_shape, input.data(), output, nullptr);
    EXPECT_EQ(0, std::memcmp(&neg_inf, output, sizeof(float)));
  }

  // Vector 3D path with padding.
  {
    const int64_t input_shape[] = {1, 1, 3, 3, 5};
    const int64_t output_shape[] = {1, 1, 4, 4, 6};
    const int64_t kernel[] = {2, 2, 2};
    const int64_t pads[] = {1, 1, 1, 1, 1, 1};
    const int64_t stride[] = {1, 1, 1};
    std::vector<float> input(45, neg_inf);
    std::vector<float> output(96, 0.0f);
    MlasPool(MlasMaximumPooling, 3, input_shape, kernel, pads, stride,
             output_shape, input.data(), output.data(), nullptr);
    for (size_t i = 0; i < output.size(); i++) {
      EXPECT_EQ(0, std::memcmp(&neg_inf, &output[i], sizeof(float))) << "i=" << i;
    }
  }

  // Generic 3D path (stride > 2) with empty padded windows and valid all--inf windows.
  {
    const int64_t input_shape[] = {1, 1, 2, 2, 2};
    const int64_t output_shape[] = {1, 1, 2, 2, 2};
    const int64_t kernel[] = {2, 2, 2};
    const int64_t pads[] = {2, 2, 2, 3, 3, 3};
    const int64_t stride[] = {3, 3, 3};
    std::vector<float> input(8, neg_inf);
    std::vector<float> output(8, 0.0f);
    MlasPool(MlasMaximumPooling, 3, input_shape, kernel, pads, stride,
             output_shape, input.data(), output.data(), nullptr);
    for (size_t i = 0; i < 7; i++) {
      EXPECT_EQ(0, std::memcmp(&lowest, &output[i], sizeof(float))) << "i=" << i;
    }
    EXPECT_EQ(0, std::memcmp(&neg_inf, &output[7], sizeof(float)));
  }
}
