// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <limits>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "test/common/random_generator.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
TEST(ConvIntegerTest, WithoutPadding_2D_u8u8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10});
  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {2, 2,
                          2, 2});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<uint8_t>("w_zero_point", {}, {1});
  std::vector<int64_t> y_dims{1, 1, 2, 2};
  test.AddOutput<int32_t>("y", y_dims,
                          {12, 16,
                           24, 28});
  test.Run();
}

TEST(ConvIntegerTest, WithPadding_2D_u8u8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10});
  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {2, 2,
                          2, 2});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<uint8_t>("w_zero_point", {}, {1});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 3, 5, 3,
                           5, 12, 16, 9,
                           11, 24, 28, 15,
                           7, 15, 17, 9});
  test.Run();
}

TEST(ConvIntegerTest, WithGroup_2D_u8u8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 3, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10,
                          11, 12, 13,
                          14, 15, 16,
                          17, 18, 19,
                          20, 21, 22,
                          23, 24, 25,
                          26, 27, 28});
  std::vector<int64_t> w_dims{3, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {11, 12,
                          12, 11,
                          13, 14,
                          14, 13,
                          15, 16,
                          16, 15});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<uint8_t>("w_zero_point", {}, {10});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute("group", static_cast<int64_t>(3));
  std::vector<int64_t> y_dims{1, 3, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 4, 7, 6,
                           6, 18, 24, 15,
                           15, 36, 42, 24,
                           14, 23, 26, 9,
                           30, 73, 80, 48,
                           79, 168, 182, 96,
                           100, 210, 224, 117,
                           64, 116, 123, 54,
                           95, 214, 225, 126,
                           224, 462, 484, 249,
                           257, 528, 550, 282,
                           150, 281, 292, 135});
  test.Run();
}

TEST(ConvIntegerTest, WithPadding_3D_u8u8) {
  // TODO: Unskip when fixed #41968513
  if (DefaultDmlExecutionProvider().get() != nullptr) {
    GTEST_SKIP() << "Skipping because of the following error: AbiCustomRegistry.cpp(507): The parameter is incorrect.";
  }

  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10,
                          11, 12, 13,
                          14, 15, 16,
                          17, 18, 19,
                          20, 21, 22,
                          23, 24, 25,
                          26, 27, 28});
  std::vector<int64_t> w_dims{1, 1, 2, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {11, 11,
                          11, 11,
                          11, 11,
                          11, 11});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<uint8_t>("w_zero_point", {}, {10});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1, 1, 1});
  std::vector<int64_t> y_dims{1, 1, 4, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 3, 5, 3,
                           5, 12, 16, 9,
                           11, 24, 28, 15,
                           7, 15, 17, 9,
                           11, 24, 28, 15,
                           28, 60, 68, 36,
                           40, 84, 92, 48,
                           23, 48, 52, 27,
                           29, 60, 64, 33,
                           64, 132, 140, 72,
                           76, 156, 164, 84,
                           41, 84, 88, 45,
                           19, 39, 41, 21,
                           41, 84, 88, 45,
                           47, 96, 100, 51,
                           25, 51, 53, 27});
  test.Run();
}

TEST(ConvIntegerTest, Pointwise_2D_u8u8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10});
  std::vector<int64_t> w_dims{1, 1, 1, 1};
  test.AddInput<uint8_t>("w", w_dims, {5});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<uint8_t>("w_zero_point", {}, {1});
  std::vector<int64_t> y_dims{1, 1, 3, 3};
  test.AddOutput<int32_t>("y", y_dims,
                          {4, 8, 12,
                           16, 20, 24,
                           28, 32, 36});
  test.Run();
}

TEST(ConvIntegerTest, Pointwise_3D_u8u8) {
  // TODO: Unskip when fixed #41968513
  if (DefaultDmlExecutionProvider().get() != nullptr) {
    GTEST_SKIP() << "Skipping because of the following error: AbiCustomRegistry.cpp(507): The parameter is incorrect.";
  }

  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10,
                          11, 12, 13,
                          14, 15, 16,
                          17, 18, 19,
                          20, 21, 22,
                          23, 24, 25,
                          26, 27, 28});
  std::vector<int64_t> w_dims{1, 1, 1, 1, 1};
  test.AddInput<uint8_t>("w", w_dims, {5});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<uint8_t>("w_zero_point", {}, {1});
  std::vector<int64_t> y_dims{1, 1, 3, 3, 3};
  test.AddOutput<int32_t>("y", y_dims,
                          {4, 8, 12,
                           16, 20, 24,
                           28, 32, 36,
                           40, 44, 48,
                           52, 56, 60,
                           64, 68, 72,
                           76, 80, 84,
                           88, 92, 96,
                           100, 104, 108});
  test.Run();
}

TEST(ConvIntegerTest, WithStride2_2D_u8u8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<uint8_t>("x", x_dims,
                         {10, 11, 12, 13, 14, 15, 16,
                          20, 21, 22, 23, 24, 25, 26,
                          30, 31, 32, 33, 34, 35, 36,
                          40, 41, 42, 43, 44, 45, 46,
                          50, 51, 52, 53, 54, 55, 56,
                          60, 61, 62, 63, 64, 65, 66,
                          70, 71, 72, 73, 74, 75, 76});
  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("w", w_dims,
                         {11, 12, 11,
                          12, 13, 12,
                          11, 12, 11});
  test.AddInput<uint8_t>("x_zero_point", {}, {10});
  test.AddInput<uint8_t>("w_zero_point", {}, {10});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {2, 2});
  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {33, 62, 84, 75,
                           224, 330, 360, 282,
                           444, 630, 660, 502,
                           453, 642, 664, 495});
  // Exercise the (stride_w = 2) path inside Math::Im2col.
  test.Run();
}

TEST(ConvIntegerTest, WithStride3_2D_u8u8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<uint8_t>("x", x_dims,
                         {10, 11, 12, 13, 14, 15, 16,
                          20, 21, 22, 23, 24, 25, 26,
                          30, 31, 32, 33, 34, 35, 36,
                          40, 41, 42, 43, 44, 45, 46,
                          50, 51, 52, 53, 54, 55, 56,
                          60, 61, 62, 63, 64, 65, 66,
                          70, 71, 72, 73, 74, 75, 76});
  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("w", w_dims,
                         {11, 12, 11,
                          12, 13, 12,
                          11, 12, 11});
  test.AddInput<uint8_t>("x_zero_point", {}, {10});
  test.AddInput<uint8_t>("w_zero_point", {}, {10});
  test.AddAttribute<std::vector<int64_t>>("pads", {2, 2, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {3, 3});
  std::vector<int64_t> y_dims{1, 1, 3, 3};
  test.AddOutput<int32_t>("y", y_dims,
                          {0, 8, 20,
                           80, 330, 375,
                           200, 780, 825});
  // Exercise the (stride_w > 2) path inside Math::Im2col.
  test.Run();
}

TEST(ConvIntegerTest, WithoutPadding_2D_u8s8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10});
  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -9,
                         -9, -9});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});
  std::vector<int64_t> y_dims{1, 1, 2, 2};
  test.AddOutput<int32_t>("y", y_dims,
                          {12, 16,
                           24, 28});
  test.Run();
}

TEST(ConvIntegerTest, WithPadding_2D_u8s8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10});
  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -9,
                         -9, -9});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 3, 5, 3,
                           5, 12, 16, 9,
                           11, 24, 28, 15,
                           7, 15, 17, 9});
  test.Run();
}

TEST(ConvIntegerTest, WithGroup_2D_u8s8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 3, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10,
                          11, 12, 13,
                          14, 15, 16,
                          17, 18, 19,
                          20, 21, 22,
                          23, 24, 25,
                          26, 27, 28});
  std::vector<int64_t> w_dims{3, 1, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -8,
                         -8, -9,
                         -7, -6,
                         -6, -7,
                         -5, -4,
                         -4, -5});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute("group", static_cast<int64_t>(3));
  std::vector<int64_t> y_dims{1, 3, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 4, 7, 6,
                           6, 18, 24, 15,
                           15, 36, 42, 24,
                           14, 23, 26, 9,
                           30, 73, 80, 48,
                           79, 168, 182, 96,
                           100, 210, 224, 117,
                           64, 116, 123, 54,
                           95, 214, 225, 126,
                           224, 462, 484, 249,
                           257, 528, 550, 282,
                           150, 281, 292, 135});
  test.Run();
}

TEST(ConvIntegerTest, WithPadding_3D_u8s8) {
  // TODO: Unskip when fixed #41968513
  if (DefaultDmlExecutionProvider().get() != nullptr) {
    GTEST_SKIP() << "Skipping because of the following error: AbiCustomRegistry.cpp(507): The parameter is incorrect.";
  }

  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10,
                          11, 12, 13,
                          14, 15, 16,
                          17, 18, 19,
                          20, 21, 22,
                          23, 24, 25,
                          26, 27, 28});
  std::vector<int64_t> w_dims{1, 1, 2, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -9,
                         -9, -9,
                         -9, -9,
                         -9, -9});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1, 1, 1});
  std::vector<int64_t> y_dims{1, 1, 4, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 3, 5, 3,
                           5, 12, 16, 9,
                           11, 24, 28, 15,
                           7, 15, 17, 9,
                           11, 24, 28, 15,
                           28, 60, 68, 36,
                           40, 84, 92, 48,
                           23, 48, 52, 27,
                           29, 60, 64, 33,
                           64, 132, 140, 72,
                           76, 156, 164, 84,
                           41, 84, 88, 45,
                           19, 39, 41, 21,
                           41, 84, 88, 45,
                           47, 96, 100, 51,
                           25, 51, 53, 27});
  test.Run();
}

TEST(ConvIntegerTest, WithStride2_2D_u8s8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<uint8_t>("x", x_dims,
                         {10, 11, 12, 13, 14, 15, 16,
                          20, 21, 22, 23, 24, 25, 26,
                          30, 31, 32, 33, 34, 35, 36,
                          40, 41, 42, 43, 44, 45, 46,
                          50, 51, 52, 53, 54, 55, 56,
                          60, 61, 62, 63, 64, 65, 66,
                          70, 71, 72, 73, 74, 75, 76});
  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -8, -9,
                         -8, -7, -8,
                         -9, -8, -9});
  test.AddInput<uint8_t>("x_zero_point", {}, {10});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {2, 2});
  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {33, 62, 84, 75,
                           224, 330, 360, 282,
                           444, 630, 660, 502,
                           453, 642, 664, 495});
  // Exercise the (stride_w = 2) path inside Math::Im2col.
  test.Run();
}

TEST(ConvIntegerTest, WithStride3_2D_u8s8) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<uint8_t>("x", x_dims,
                         {10, 11, 12, 13, 14, 15, 16,
                          20, 21, 22, 23, 24, 25, 26,
                          30, 31, 32, 33, 34, 35, 36,
                          40, 41, 42, 43, 44, 45, 46,
                          50, 51, 52, 53, 54, 55, 56,
                          60, 61, 62, 63, 64, 65, 66,
                          70, 71, 72, 73, 74, 75, 76});
  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -8, -9,
                         -8, -7, -8,
                         -9, -8, -9});
  test.AddInput<uint8_t>("x_zero_point", {}, {10});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});
  test.AddAttribute<std::vector<int64_t>>("pads", {2, 2, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {3, 3});
  std::vector<int64_t> y_dims{1, 1, 3, 3};
  test.AddOutput<int32_t>("y", y_dims,
                          {0, 8, 20,
                           80, 330, 375,
                           200, 780, 825});
  // Exercise the (stride_w > 2) path inside Math::Im2col.
  test.Run();
}

TEST(ConvIntegerTest, WithoutPadding_2D_s8s8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("x", x_dims,
                        {-1, 2, -3,
                         4, -5, 6,
                         -7, 8, -9});

  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {1, -2,
                         3, -4});

  test.AddInput<int8_t>("x_zero_point", {}, {0});
  test.AddInput<int8_t>("w_zero_point", {}, {0});

  std::vector<int64_t> y_dims{1, 1, 2, 2};
  test.AddOutput<int32_t>("y", y_dims,
                          {27, -31,
                           -39, 43});

  test.Run();
}

TEST(ConvIntegerTest, WithPadding_2D_s8s8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("x", x_dims,
                        {-1, 2, -3,
                         4, -5, 6,
                         -7, 8, -9});

  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {1, -2,
                         3, -4});

  test.AddInput<int8_t>("x_zero_point", {}, {0});
  test.AddInput<int8_t>("w_zero_point", {}, {0});

  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});

  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {4, -11, 18, -9,
                           -14, 27, -31, 15,
                           20, -39, 43, -21,
                           14, -23, 26, -9});

  test.Run();
}

TEST(ConvIntegerTest, WithGroup_2D_s8s8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 3, 3, 3};
  test.AddInput<int8_t>("x", x_dims,
                        {2, 3, 4,
                         5, 6, 7,
                         8, 9, 10,
                         11, 12, 13,
                         14, 15, 16,
                         17, 18, 19,
                         20, 21, 22,
                         23, 24, 25,
                         26, 27, 28});

  std::vector<int64_t> w_dims{3, 1, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -8,
                         -8, -9,
                         -7, -6,
                         -6, -7,
                         -5, -4,
                         -4, -5});

  test.AddInput<int8_t>("x_zero_point", {}, {1});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});

  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute("group", static_cast<int64_t>(3));

  std::vector<int64_t> y_dims{1, 3, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 4, 7, 6,
                           6, 18, 24, 15,
                           15, 36, 42, 24,
                           14, 23, 26, 9,
                           30, 73, 80, 48,
                           79, 168, 182, 96,
                           100, 210, 224, 117,
                           64, 116, 123, 54,
                           95, 214, 225, 126,
                           224, 462, 484, 249,
                           257, 528, 550, 282,
                           150, 281, 292, 135});

  test.Run();
}

TEST(ConvIntegerTest, WithPadding_3D_s8s8) {
  // TODO: Unskip when fixed #41968513
  if (DefaultDmlExecutionProvider().get() != nullptr) {
    GTEST_SKIP() << "Skipping because of the following error: AbiCustomRegistry.cpp(507): The parameter is incorrect.";
  }

  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 3, 3, 3};
  test.AddInput<int8_t>("x", x_dims,
                        {2, 3, 4,
                         5, 6, 7,
                         8, 9, 10,
                         11, 12, 13,
                         14, 15, 16,
                         17, 18, 19,
                         20, 21, 22,
                         23, 24, 25,
                         26, 27, 28});

  std::vector<int64_t> w_dims{1, 1, 2, 2, 2};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -9,
                         -9, -9,
                         -9, -9,
                         -9, -9});

  test.AddInput<int8_t>("x_zero_point", {}, {1});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});

  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1, 1, 1});

  std::vector<int64_t> y_dims{1, 1, 4, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 3, 5, 3,
                           5, 12, 16, 9,
                           11, 24, 28, 15,
                           7, 15, 17, 9,
                           11, 24, 28, 15,
                           28, 60, 68, 36,
                           40, 84, 92, 48,
                           23, 48, 52, 27,
                           29, 60, 64, 33,
                           64, 132, 140, 72,
                           76, 156, 164, 84,
                           41, 84, 88, 45,
                           19, 39, 41, 21,
                           41, 84, 88, 45,
                           47, 96, 100, 51,
                           25, 51, 53, 27});

  test.Run();
}

TEST(ConvIntegerTest, WithStride2_2D_s8s8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<int8_t>("x", x_dims,
                        {10, 11, 12, 13, 14, 15, 16,
                         20, 21, 22, 23, 24, 25, 26,
                         30, 31, 32, 33, 34, 35, 36,
                         40, 41, 42, 43, 44, 45, 46,
                         50, 51, 52, 53, 54, 55, 56,
                         60, 61, 62, 63, 64, 65, 66,
                         70, 71, 72, 73, 74, 75, 76});

  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -8, -9,
                         -8, -7, -8,
                         -9, -8, -9});

  test.AddInput<int8_t>("x_zero_point", {}, {10});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});

  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {2, 2});

  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {33, 62, 84, 75,
                           224, 330, 360, 282,
                           444, 630, 660, 502,
                           453, 642, 664, 495});
  // Exercise the (stride_w = 2) path inside Math::Im2col.

  test.Run();
}

TEST(ConvIntegerTest, WithStride3_2D_s8s8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<int8_t>("x", x_dims,
                        {10, 11, 12, 13, 14, 15, 16,
                         20, 21, 22, 23, 24, 25, 26,
                         30, 31, 32, 33, 34, 35, 36,
                         40, 41, 42, 43, 44, 45, 46,
                         50, 51, 52, 53, 54, 55, 56,
                         60, 61, 62, 63, 64, 65, 66,
                         70, 71, 72, 73, 74, 75, 76});

  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("w", w_dims,
                        {-9, -8, -9,
                         -8, -7, -8,
                         -9, -8, -9});

  test.AddInput<int8_t>("x_zero_point", {}, {10});
  test.AddInput<int8_t>("w_zero_point", {}, {-10});

  test.AddAttribute<std::vector<int64_t>>("pads", {2, 2, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {3, 3});

  std::vector<int64_t> y_dims{1, 1, 3, 3};
  test.AddOutput<int32_t>("y", y_dims,
                          {0, 8, 20,
                           80, 330, 375,
                           200, 780, 825});
  // Exercise the (stride_w > 2) path inside Math::Im2col.

  test.Run();
}

TEST(ConvIntegerTest, WithoutPadding_2D_s8u8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("x", x_dims,
                        {-1, 2, -3,
                         4, -5, 6,
                         -7, 8, -9});

  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {1, 2,
                          3, 4});

  test.AddInput<int8_t>("x_zero_point", {}, {0});
  test.AddInput<uint8_t>("w_zero_point", {}, {0});

  std::vector<int64_t> y_dims{1, 1, 2, 2};
  test.AddOutput<int32_t>("y", y_dims,
                          {-5, 5,
                           5, -5});

  test.Run();
}

TEST(ConvIntegerTest, WithPadding_2D_s8u8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<int8_t>("x", x_dims,
                        {-1, 2, -3,
                         4, -5, 6,
                         -7, 8, -9});

  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {1, 2,
                          3, 4});

  test.AddInput<int8_t>("x_zero_point", {}, {0});
  test.AddInput<uint8_t>("w_zero_point", {}, {0});
  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});

  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {-4, 5, -6, -9,
                           14, -5, 5, 15,
                           -20, 5, -5, -21,
                           -14, 9, -10, -9});

  test.Run();
}

TEST(ConvIntegerTest, WithGroup_2D_s8u8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 3, 3, 3};
  test.AddInput<int8_t>("x", x_dims,
                        {2, 3, 4,
                         5, 6, 7,
                         8, 9, 10,
                         11, 12, 13,
                         14, 15, 16,
                         17, 18, 19,
                         20, 21, 22,
                         23, 24, 25,
                         26, 27, 28});

  std::vector<int64_t> w_dims{3, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {11, 12,
                          12, 11,
                          13, 14,
                          14, 13,
                          15, 16,
                          16, 15});

  test.AddInput<int8_t>("x_zero_point", {}, {1});
  test.AddInput<uint8_t>("w_zero_point", {}, {10});

  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute("group", static_cast<int64_t>(3));

  std::vector<int64_t> y_dims{1, 3, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {1, 4, 7, 6,
                           6, 18, 24, 15,
                           15, 36, 42, 24,
                           14, 23, 26, 9,
                           30, 73, 80, 48,
                           79, 168, 182, 96,
                           100, 210, 224, 117,
                           64, 116, 123, 54,
                           95, 214, 225, 126,
                           224, 462, 484, 249,
                           257, 528, 550, 282,
                           150, 281, 292, 135});

  test.Run();
}

TEST(ConvIntegerTest, WithStride2_2D_s8u8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<int8_t>("x", x_dims,
                        {10, 11, 12, 13, 14, 15, 16,
                         20, 21, 22, 23, 24, 25, 26,
                         30, 31, 32, 33, 34, 35, 36,
                         40, 41, 42, 43, 44, 45, 46,
                         50, 51, 52, 53, 54, 55, 56,
                         60, 61, 62, 63, 64, 65, 66,
                         70, 71, 72, 73, 74, 75, 76});

  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("w", w_dims,
                         {11, 12, 11,
                          12, 13, 12,
                          11, 12, 11});

  test.AddInput<int8_t>("x_zero_point", {}, {10});
  test.AddInput<uint8_t>("w_zero_point", {}, {10});

  test.AddAttribute<std::vector<int64_t>>("pads", {1, 1, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {2, 2});

  std::vector<int64_t> y_dims{1, 1, 4, 4};
  test.AddOutput<int32_t>("y", y_dims,
                          {33, 62, 84, 75,
                           224, 330, 360, 282,
                           444, 630, 660, 502,
                           453, 642, 664, 495});

  test.Run();
}

TEST(ConvIntegerTest, WithStride3_2D_s8u8) {
  OpTester test("ConvInteger", 10);

  std::vector<int64_t> x_dims{1, 1, 7, 7};
  test.AddInput<int8_t>("x", x_dims,
                        {10, 11, 12, 13, 14, 15, 16,
                         20, 21, 22, 23, 24, 25, 26,
                         30, 31, 32, 33, 34, 35, 36,
                         40, 41, 42, 43, 44, 45, 46,
                         50, 51, 52, 53, 54, 55, 56,
                         60, 61, 62, 63, 64, 65, 66,
                         70, 71, 72, 73, 74, 75, 76});

  std::vector<int64_t> w_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("w", w_dims,
                         {11, 12, 11,
                          12, 13, 12,
                          11, 12, 11});

  test.AddInput<int8_t>("x_zero_point", {}, {10});
  test.AddInput<uint8_t>("w_zero_point", {}, {10});

  test.AddAttribute<std::vector<int64_t>>("pads", {2, 2, 1, 1});
  test.AddAttribute<std::vector<int64_t>>("strides", {3, 3});

  std::vector<int64_t> y_dims{1, 1, 3, 3};
  test.AddOutput<int32_t>("y", y_dims,
                          {0, 8, 20,
                           80, 330, 375,
                           200, 780, 825});

  test.Run();
}

TEST(ConvIntegerTest, NoXZeroPoint) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10});
  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {2, 2,
                          2, 2});
  test.AddOptionalInputEdge<uint8_t>();
  test.AddInput<uint8_t>("w_zero_point", {}, {1});
  std::vector<int64_t> y_dims{1, 1, 2, 2};
  test.AddOutput<int32_t>("y", y_dims,
                          {16, 20,
                           28, 32});
  test.Run();
}

// provide optional input with empty name for w. tests that input args == 4 but the w_zero_point does not exist.
TEST(ConvIntegerTest, NoWZeroPoint) {
  OpTester test("ConvInteger", 10);
  std::vector<int64_t> x_dims{1, 1, 3, 3};
  test.AddInput<uint8_t>("x", x_dims,
                         {2, 3, 4,
                          5, 6, 7,
                          8, 9, 10});
  std::vector<int64_t> w_dims{1, 1, 2, 2};
  test.AddInput<uint8_t>("w", w_dims,
                         {2, 2,
                          2, 2});
  test.AddInput<uint8_t>("x_zero_point", {}, {1});
  test.AddOptionalInputEdge<uint8_t>();
  std::vector<int64_t> y_dims{1, 1, 2, 2};
  test.AddOutput<int32_t>("y", y_dims,
                          {24, 32,
                           48, 56});
  test.Run();
}

TEST(ConvIntegerTest, Rank1InputRejected) {
  OpTester test("ConvInteger", 10);
  test.AddShapeToTensorData(false);  // must precede AddInput/AddOutput so runtime rank reaches the kernel
  test.AddInput<uint8_t>("x", {4}, {1, 2, 3, 4});
  test.AddInput<uint8_t>("w", {2, 2, 1, 1}, {1, 1, 1, 1});
  test.AddOutput<int32_t>("y", {1}, {0});

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "X num_dims does not match W num_dims", {}, nullptr, &eps);
}

TEST(ConvIntegerTest, Rank2InputAndWeightRejected) {
  OpTester test("ConvInteger", 10);
  test.AddShapeToTensorData(false);  // must precede AddInput/AddOutput so runtime rank reaches the kernel
  test.AddInput<uint8_t>("x", {1, 1}, {1});
  test.AddInput<uint8_t>("w", {1, 1}, {1});
  test.AddOutput<int32_t>("y", {1, 1}, {0});

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "X num_dims must be >= 3", {}, nullptr, &eps);
}

// Compares a depthwise convolution with a direct evaluation of the definition, over the whole range of the types.
template <typename XType, typename WType>
void TestDepthwise(int64_t batch, int64_t channels, const std::vector<int64_t>& input_shape,
                   const std::vector<int64_t>& kernel_shape, const std::vector<int64_t>& strides,
                   const std::vector<int64_t>& dilations, const std::vector<int64_t>& pads,
                   bool constant_filter = true, int64_t multiplier = 1) {
  const size_t rank = input_shape.size();
  const int64_t output_channels = channels * multiplier;

  std::vector<int64_t> x_dims{batch, channels};
  std::vector<int64_t> w_dims{output_channels, 1};
  std::vector<int64_t> y_dims{batch, output_channels};
  for (size_t i = 0; i < rank; ++i) {
    const int64_t kernel_extent = dilations[i] * (kernel_shape[i] - 1) + 1;
    x_dims.push_back(input_shape[i]);
    w_dims.push_back(kernel_shape[i]);
    y_dims.push_back((input_shape[i] + pads[i] + pads[rank + i] - kernel_extent) / strides[i] + 1);
  }

  RandomValueGenerator random{};
  const auto generate = [&random](const std::vector<int64_t>& dims, auto type) {
    using T = decltype(type);
    const auto values = random.Uniform<int32_t>(dims, std::numeric_limits<T>::min(),
                                                std::numeric_limits<T>::max() + 1);
    std::vector<T> result;
    result.reserve(values.size());
    for (int32_t value : values) {
      result.push_back(static_cast<T>(value));
    }
    return result;
  };
  const std::vector<XType> x = generate(x_dims, XType{});
  const std::vector<WType> w = generate(w_dims, WType{});
  const XType x_zero_point = static_cast<XType>(std::is_signed_v<XType> ? -7 : 119);
  const WType w_zero_point = static_cast<WType>(std::is_signed_v<WType> ? 5 : 131);

  const int64_t input_size = TensorShape(input_shape).Size();
  const int64_t output_size = TensorShape(y_dims).SizeFromDimension(2);
  const int64_t kernel_size = TensorShape(kernel_shape).Size();

  std::vector<int32_t> y;
  y.reserve(static_cast<size_t>(TensorShape(y_dims).Size()));
  for (int64_t n = 0; n < batch; ++n) {
    for (int64_t m = 0; m < output_channels; ++m) {
      const XType* x_image = x.data() + (n * channels + m / multiplier) * input_size;
      const WType* filter = w.data() + m * kernel_size;
      for (int64_t o = 0; o < output_size; ++o) {
        int32_t sum = 0;
        for (int64_t k = 0; k < kernel_size; ++k) {
          // Find the input element, starting at the last dimension.
          int64_t output_index = o, kernel_index = k, offset = 0, pitch = 1;
          bool is_padding = false;
          for (size_t i = rank; i-- > 0;) {
            const int64_t position = (output_index % y_dims[i + 2]) * strides[i] +
                                     (kernel_index % kernel_shape[i]) * dilations[i] - pads[i];
            is_padding |= position < 0 || position >= input_shape[i];
            offset += position * pitch;
            pitch *= input_shape[i];
            output_index /= y_dims[i + 2];
            kernel_index /= kernel_shape[i];
          }
          if (!is_padding) {
            sum += (x_image[offset] - x_zero_point) * (filter[k] - w_zero_point);
          }
        }
        y.push_back(sum);
      }
    }
  }

  OpTester test("ConvInteger", 10);
  test.AddInput<XType>("x", x_dims, x);
  test.AddInput<WType>("w", w_dims, w, constant_filter);
  test.AddInput<XType>("x_zero_point", {}, {x_zero_point});
  test.AddInput<WType>("w_zero_point", {}, {w_zero_point});
  test.AddAttribute("group", channels);
  test.AddAttribute("strides", strides);
  test.AddAttribute("dilations", dilations);
  test.AddAttribute("pads", pads);
  test.AddOutput<int32_t>("y", y_dims, y);

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

// MlasConvDepthwise computes 16 or 8 channels at a time, 40 channels need both. The 2D input and output have more than
// one block of elements.
template <typename XType, typename WType>
void TestDepthwiseShapes() {
  TestDepthwise<XType, WType>(2, 40, {19, 33}, {3, 5}, {2, 1}, {1, 2}, {1, 3, 0, 2});
  TestDepthwise<XType, WType>(1, 40, {6, 5, 7}, {2, 3, 3}, {1, 2, 1}, {2, 1, 1}, {1, 0, 1, 0, 2, 1});
}

TEST(ConvIntegerTest, Depthwise_u8u8) {
  TestDepthwiseShapes<uint8_t, uint8_t>();
}

TEST(ConvIntegerTest, Depthwise_u8s8) {
  TestDepthwiseShapes<uint8_t, int8_t>();
}

// On 32-bit x86 this uses MlasGemm, which can saturate for int8 input and uint8 weights.
#if !defined(_M_IX86)
TEST(ConvIntegerTest, Depthwise_s8u8) {
  TestDepthwiseShapes<int8_t, uint8_t>();
}
#endif

TEST(ConvIntegerTest, Depthwise_s8s8) {
  TestDepthwiseShapes<int8_t, int8_t>();
}

TEST(ConvIntegerTest, Depthwise_NonConstantFilter) {
  TestDepthwise<uint8_t, uint8_t>(1, 40, {12, 12}, {3, 3}, {1, 1}, {1, 1}, {1, 1, 1, 1}, false);
}

// These use one MlasGemm per group.
TEST(ConvIntegerTest, Depthwise_Fallback) {
  TestDepthwise<uint8_t, uint8_t>(1, 40, {300}, {9}, {1}, {2}, {3, 1});
  TestDepthwise<uint8_t, uint8_t>(1, 43, {12, 12}, {3, 3}, {1, 1}, {1, 1}, {1, 1, 1, 1});
  TestDepthwise<uint8_t, uint8_t>(1, 40, {12, 12}, {3, 3}, {1, 1}, {1, 1}, {1, 1, 1, 1}, true, /*multiplier*/ 2);
}

// These have as many output channels as input channels or groups, but two input channels per group.
TEST(ConvIntegerTest, Grouped_NotDepthwise) {
  const auto run = [](int64_t input_channels, int64_t output_channels, int64_t group) {
    OpTester test("ConvInteger", 10);
    test.AddInput<uint8_t>("x", {1, input_channels, 4, 4},
                           std::vector<uint8_t>(static_cast<size_t>(input_channels * 16), 1));
    test.AddInput<uint8_t>("w", {output_channels, 2, 3, 3},
                           std::vector<uint8_t>(static_cast<size_t>(output_channels * 18), 1));
    test.AddAttribute("group", group);
    test.AddOutput<int32_t>("y", {1, output_channels, 2, 2},
                            std::vector<int32_t>(static_cast<size_t>(output_channels * 4), 18));

    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  };
  run(/*input_channels*/ 40, /*output_channels*/ 40, /*group*/ 20);
  run(/*input_channels*/ 80, /*output_channels*/ 40, /*group*/ 40);
}

}  // namespace test
}  // namespace onnxruntime
