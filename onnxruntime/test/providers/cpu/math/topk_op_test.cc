// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/common/cuda_op_test_utils.h"

namespace onnxruntime {
namespace test {

template <typename T = float>
static void RunTest(int op_set,
                    int64_t k,
                    const std::vector<T>& input_vals,
                    const std::vector<int64_t>& input_dimensions,
                    const std::vector<T>& expected_vals,
                    const std::vector<int64_t>& expected_indices,
                    const std::vector<int64_t>& expected_dimensions,
                    bool is_tensorrt_supported = true,
                    int64_t axis = -1,
                    int64_t largest = 1,
                    int64_t sorted = 1,
                    OpTester::ExpectResult expect_result = OpTester::ExpectResult::kExpectSuccess,
                    const std::string& expected_err_str = "",
                    bool cuda_only = false) {
  OpTester test("TopK", op_set);

  // Attributes
  if (axis != -1)
    test.AddAttribute("axis", axis);
  if (op_set <= 9)
    test.AddAttribute("k", k);
  if (op_set >= 11 && largest != 1)
    test.AddAttribute("largest", largest);
  if (op_set >= 11 && sorted != 1)
    test.AddAttribute("sorted", sorted);

  // Inputs
  test.AddInput<T>("X", input_dimensions, input_vals);
  if (op_set >= 10)
    test.AddInput<int64_t>("K", {1}, {k});

  // Outputs
  if (sorted == 1) {
    test.AddOutput<T>("Values", expected_dimensions, expected_vals);
    test.AddOutput<int64_t>("Indices", expected_dimensions, expected_indices);
  } else {
    test.AddOutput<T>("Values", expected_dimensions, expected_vals, true);
    test.AddOutput<int64_t>("Indices", expected_dimensions, expected_indices, true);
  }

  // Run test and check results
  std::unordered_set<std::string> excluded_providers;
  if (!is_tensorrt_supported) {
    excluded_providers.insert(kTensorrtExecutionProvider);  // Disable TensorRT because of unsupported data types
  }
  if (cuda_only) {
    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(session_options).ConfigEp(DefaultCudaExecutionProvider()).RunWithConfig();
    return;
  }
  test.Run(expect_result, expected_err_str, excluded_providers);
}

TEST(TopKOperator, EmptyOuterDimension) {
  for (int opset : {9, 11}) {
    SCOPED_TRACE(opset);
    OpTester test("TopK", opset);
    test.AddAttribute("axis", int64_t{1});
    if (opset == 9) {
      test.AddAttribute("k", int64_t{1});
    }

    test.AddInput<float>("X", {0, 5}, {});
    if (opset >= 10) {
      test.AddInput<int64_t>("K", {1}, {1});
    }
    test.AddOutput<float>("Values", {0, 1}, {});
    test.AddOutput<int64_t>("Indices", {0, 1}, {});

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

TEST(TopKOperator, Top1DefaultAxisOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<float> expected_vals = {0.4f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1};
  std::vector<int64_t> expected_dimensions = {2, 1};
  RunTest(9, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, Top1DefaultAxisOpset9_double) {
  std::vector<double> input_vals = {0.1, 0.3, 0.2, 0.4, 0.1, 0.3, 0.3, 0.2};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<double> expected_vals = {0.4, 0.3};
  std::vector<int64_t> expected_indices = {3, 1};
  std::vector<int64_t> expected_dimensions = {2, 1};
  RunTest(9, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, Top2DefaultAxisOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.4f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<float> expected_vals = {0.4f, 0.3f, 0.4f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(9, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, Top2DefaultAxisOpset9_double) {
  std::vector<double> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.4f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<double> expected_vals = {0.4f, 0.3f, 0.4f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(9, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, Top3DefaultAxisOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.4f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<float> expected_vals = {0.4f, 0.3f, 0.2f, 0.4f, 0.3f, 0.2f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 2, 1, 3};
  std::vector<int64_t> expected_dimensions = {2, 3};
  RunTest(9, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, Top3DefaultAxisOpset9_double) {
  std::vector<double> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.4f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<double> expected_vals = {0.4f, 0.3f, 0.2f, 0.4f, 0.3f, 0.2f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 2, 1, 3};
  std::vector<int64_t> expected_dimensions = {2, 3};
  RunTest(9, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopAllDefaultAxisOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<float> expected_vals = {0.4f, 0.3f, 0.2f, 0.1f, 0.3f, 0.3f, 0.2f, 0.1f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 0, 1, 2, 3, 0};
  std::vector<int64_t> expected_dimensions = {2, 4};
  RunTest(9, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopAllDefaultAxisOpset9_double) {
  std::vector<double> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<double> expected_vals = {0.4f, 0.3f, 0.2f, 0.1f, 0.3f, 0.3f, 0.2f, 0.1f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 0, 1, 2, 3, 0};
  std::vector<int64_t> expected_dimensions = {2, 4};
  RunTest(9, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, Top1ExplicitAxisOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<float> expected_vals = {0.3f, 0.4f};
  std::vector<int64_t> expected_indices = {3, 1};
  std::vector<int64_t> expected_dimensions = {1, 2};
  int64_t axis = 0;
  RunTest(9, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, Top1ExplicitAxisOpset9_double) {
  std::vector<double> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<double> expected_vals = {0.3f, 0.4f};
  std::vector<int64_t> expected_indices = {3, 1};
  std::vector<int64_t> expected_dimensions = {1, 2};
  int64_t axis = 0;
  RunTest(9, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, Top2ExplicitAxisOpset9) {
  std::vector<float> input_vals = {0.0f, 1.0f, 2.0f, 11.0f, 08.0f, 5.0f, 6.0f, 7.0f, 4.0f, 9.0f, 10.0f, 3.0f};
  std::vector<int64_t> input_dimensions = {3, 4};
  std::vector<float> expected_vals = {8.0f, 9.0f, 10.0f, 11.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  std::vector<int64_t> expected_indices = {1, 2, 2, 0, 2, 1, 1, 1};
  std::vector<int64_t> expected_dimensions = {2, 4};
  int64_t axis = 0;
  RunTest(9, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, Top2ExplicitAxisOpset9_double) {
  std::vector<double> input_vals = {0.0f, 1.0f, 2.0f, 11.0f, 08.0f, 5.0f, 6.0f, 7.0f, 4.0f, 9.0f, 10.0f, 3.0f};
  std::vector<int64_t> input_dimensions = {3, 4};
  std::vector<double> expected_vals = {8.0f, 9.0f, 10.0f, 11.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  std::vector<int64_t> expected_indices = {1, 2, 2, 0, 2, 1, 1, 1};
  std::vector<int64_t> expected_dimensions = {2, 4};
  int64_t axis = 0;
  RunTest(9, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, Top3ExplicitAxisOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<float> expected_vals = {0.3f, 0.4f, 0.2f, 0.3f, 0.1f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1, 1, 0, 0, 2};
  std::vector<int64_t> expected_dimensions = {3, 2};
  int64_t axis = 0;
  RunTest(9, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, Top3ExplicitAxisOpset9_double) {
  std::vector<double> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<double> expected_vals = {0.3f, 0.4f, 0.2f, 0.3f, 0.1f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1, 1, 0, 0, 2};
  std::vector<int64_t> expected_dimensions = {3, 2};
  int64_t axis = 0;
  RunTest(9, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, TopAllExplicitAxisOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<float> expected_vals = {0.3f, 0.4f, 0.2f, 0.3f, 0.1f, 0.3f, 0.1f, 0.2f};
  std::vector<int64_t> expected_indices = {3, 1, 1, 0, 0, 2, 2, 3};
  std::vector<int64_t> expected_dimensions = {4, 2};
  int64_t axis = 0;
  RunTest(9, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, TopAllExplicitAxisOpset9_double) {
  std::vector<double> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<double> expected_vals = {0.3f, 0.4f, 0.2f, 0.3f, 0.1f, 0.3f, 0.1f, 0.2f};
  std::vector<int64_t> expected_indices = {3, 1, 1, 0, 0, 2, 2, 3};
  std::vector<int64_t> expected_dimensions = {4, 2};
  int64_t axis = 0;
  RunTest(9, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, TopAllExplicitAxis1DInputOpset9) {
  std::vector<float> input_vals = {93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f, 285.0f, 527.0f, 862.0f};
  std::vector<int64_t> input_dimensions = {13};
  std::vector<float> expected_vals = {983.0f, 978.0f, 971.0f, 862.0f, 723.0f, 695.0f, 531.0f, 527.0f, 483.0f, 285.0f, 247.0f, 242.0f, 93.0f};
  std::vector<int64_t> expected_indices = {7, 3, 2, 12, 9, 1, 8, 11, 4, 10, 5, 6, 0};
  std::vector<int64_t> expected_dimensions = {13};
  int64_t axis = 0;
  RunTest(9, 13, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, TopAllExplicitAxis1DInputOpset9_double) {
  std::vector<double> input_vals = {93.0, 695.0, 971.0, 978.0, 483.0, 247.0, 242.0, 983.0, 531.0, 723.0, 285.0, 527.0, 862.0};
  std::vector<int64_t> input_dimensions = {13};
  std::vector<double> expected_vals = {983.0, 978.0, 971.0, 862.0, 723.0, 695.0, 531.0, 527.0, 483.0, 285.0, 247.0, 242.0, 93.0};
  std::vector<int64_t> expected_indices = {7, 3, 2, 12, 9, 1, 8, 11, 4, 10, 5, 6, 0};
  std::vector<int64_t> expected_dimensions = {13};
  int64_t axis = 0;
  RunTest(9, 13, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, Top1ExplicitAxisMultiDInputOpset9) {
  std::vector<float> input_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  std::vector<int64_t> input_dimensions = {2, 2, 2};
  std::vector<float> expected_vals = {3, 4, 7, 8};
  std::vector<int64_t> expected_indices = {1, 1, 1, 1};
  std::vector<int64_t> expected_dimensions = {2, 1, 2};
  int64_t axis = 1;
  RunTest(9, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, Top1ExplicitAxisMultiDInputOpset9_double) {
  std::vector<double> input_vals = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  std::vector<int64_t> input_dimensions = {2, 2, 2};
  std::vector<double> expected_vals = {3, 4, 7, 8};
  std::vector<int64_t> expected_indices = {1, 1, 1, 1};
  std::vector<int64_t> expected_dimensions = {2, 1, 2};
  int64_t axis = 1;
  RunTest(9, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

TEST(TopKOperator, InvalidKOpset9) {
  std::vector<float> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<float> expected_vals = {0.4f, 0.3f, 0.2f, 0.1f, 0.3f, 0.3f, 0.2f, 0.1f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 0, 1, 2, 3, 0};
  std::vector<int64_t> expected_dimensions = {2, 4};
  RunTest(9,
          0,
          input_vals,
          input_dimensions,
          expected_vals,
          expected_indices,
          expected_dimensions,
          true,
          1,
          1,
          1,
          OpTester::ExpectResult::kExpectFailure,
          "Invalid value for attribute k");
}

TEST(TopKOperator, InvalidKOpset9_double) {
  std::vector<double> input_vals = {0.1, 0.3, 0.2, 0.4, 0.1, 0.3, 0.3, 0.2};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<double> expected_vals = {0.4, 0.3, 0.2, 0.1, 0.3, 0.3, 0.2, 0.1};
  std::vector<int64_t> expected_indices = {3, 1, 2, 0, 1, 2, 3, 0};
  std::vector<int64_t> expected_dimensions = {2, 4};
  RunTest(9,
          0,
          input_vals,
          input_dimensions,
          expected_vals,
          expected_indices,
          expected_dimensions,
          true,
          1,
          1,
          1,
          OpTester::ExpectResult::kExpectFailure,
          "Invalid value for attribute k");
}

template <typename T>
static void top_0_default_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<T> expected_vals = {};
  std::vector<int64_t> expected_indices = {};
  std::vector<int64_t> expected_dimensions = {2, 0};
  RunTest(opset_version, 0, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, -1, 1, sorted);
}

TEST(TopKOperator, Top0DefaultAxisLargestElements) {
  top_0_default_axis<float>(10);
  top_0_default_axis<float>(11);
  top_0_default_axis<float>(11, 0);  // unsorted
  top_0_default_axis<double>(10);
  top_0_default_axis<double>(11);
  top_0_default_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_1_default_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<T> expected_vals = {0.4f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1};
  std::vector<int64_t> expected_dimensions = {2, 1};
  int64_t axis = -1;
  RunTest(opset_version, 1, input_vals, input_dimensions, expected_vals, expected_indices,
          expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, Top1DefaultAxisLargestElements) {
  top_1_default_axis<float>(10);
  top_1_default_axis<float>(11);
  top_1_default_axis<float>(11, 0);  // unsorted
  top_1_default_axis<double>(10);
  top_1_default_axis<double>(11);
  top_1_default_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_2_default_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.4f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<T> expected_vals = {0.4f, 0.3f, 0.4f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  int64_t axis = -1;
  RunTest(opset_version, 2, input_vals, input_dimensions, expected_vals, expected_indices,
          expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, Top2DefaultAxisLargestElements) {
  top_2_default_axis<float>(10);
  top_2_default_axis<float>(11);
  top_2_default_axis<float>(11, 0);  // unsorted
  top_2_default_axis<double>(10);
  top_2_default_axis<double>(11);
  top_2_default_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_3_default_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.4f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<T> expected_vals = {0.4f, 0.3f, 0.2f, 0.4f, 0.3f, 0.2f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 2, 1, 3};
  std::vector<int64_t> expected_dimensions = {2, 3};
  int64_t axis = -1;
  RunTest(opset_version, 3, input_vals, input_dimensions, expected_vals, expected_indices,
          expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, Top3DefaultAxisLargestElements) {
  top_3_default_axis<float>(10);
  top_3_default_axis<float>(11);
  top_3_default_axis<float>(11, 0);  // unsorted
  top_3_default_axis<double>(10);
  top_3_default_axis<double>(11);
  top_3_default_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_all_default_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<T> expected_vals = {0.4f, 0.3f, 0.2f, 0.1f, 0.3f, 0.3f, 0.2f, 0.1f};
  std::vector<int64_t> expected_indices = {3, 1, 2, 0, 1, 2, 3, 0};
  std::vector<int64_t> expected_dimensions = {2, 4};
  int64_t axis = -1;
  RunTest(opset_version, 4, input_vals, input_dimensions, expected_vals, expected_indices,
          expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, TopAllDefaultAxisLargestElements) {
  top_all_default_axis<float>(10);
  top_all_default_axis<float>(11);
  top_all_default_axis<float>(11, 0);  // unsorted
  top_all_default_axis<double>(10);
  top_all_default_axis<double>(11);
  top_all_default_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_1_explicit_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<T> expected_vals = {0.3f, 0.4f};
  std::vector<int64_t> expected_indices = {3, 1};
  std::vector<int64_t> expected_dimensions = {1, 2};
  int64_t axis = 0;
  RunTest(opset_version, 1, input_vals, input_dimensions, expected_vals, expected_indices,
          expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, Top1ExplicitAxisLargestElements) {
  top_1_explicit_axis<float>(10);
  top_1_explicit_axis<float>(11);
  top_1_explicit_axis<float>(11, 0);  // unsorted
  top_1_explicit_axis<double>(10);
  top_1_explicit_axis<double>(11);
  top_1_explicit_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_2_explicit_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.0f, 1.0f, 2.0f, 11.0f, 08.0f, 5.0f, 6.0f, 7.0f, 4.0f, 9.0f, 10.0f, 3.0f};
  std::vector<int64_t> input_dimensions = {3, 4};
  std::vector<T> expected_vals = {8.0f, 9.0f, 10.0f, 11.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  std::vector<int64_t> expected_indices = {1, 2, 2, 0, 2, 1, 1, 1};
  std::vector<int64_t> expected_dimensions = {2, 4};
  int64_t axis = 0;
  RunTest(opset_version, 2, input_vals, input_dimensions, expected_vals, expected_indices,
          expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, Top2ExplicitAxisLargestElements) {
  top_2_explicit_axis<float>(10);
  top_2_explicit_axis<float>(11);
  top_2_explicit_axis<float>(11, 0);  // unsorted
  top_2_explicit_axis<double>(10);
  top_2_explicit_axis<double>(11);
  top_2_explicit_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_3_explicit_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<T> expected_vals = {0.3f, 0.4f, 0.2f, 0.3f, 0.1f, 0.3f};
  std::vector<int64_t> expected_indices = {3, 1, 1, 0, 0, 2};
  std::vector<int64_t> expected_dimensions = {3, 2};
  int64_t axis = 0;
  RunTest(opset_version, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, Top3ExplicitAxisLargestElements) {
  top_3_explicit_axis<float>(10);
  top_3_explicit_axis<float>(11);
  top_3_explicit_axis<float>(11, 0);  // unsorted
  top_3_explicit_axis<double>(10);
  top_3_explicit_axis<double>(11);
  top_3_explicit_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_all_explicit_axis(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<T> expected_vals = {0.3f, 0.4f, 0.2f, 0.3f, 0.1f, 0.3f, 0.1f, 0.2f};
  std::vector<int64_t> expected_indices = {3, 1, 1, 0, 0, 2, 2, 3};
  std::vector<int64_t> expected_dimensions = {4, 2};
  int64_t axis = 0;
  RunTest(opset_version, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, TopAllExplicitAxisLargestElements) {
  top_all_explicit_axis<float>(10);
  top_all_explicit_axis<float>(11);
  top_all_explicit_axis<float>(11, 0);  // unsorted
  top_all_explicit_axis<double>(10);
  top_all_explicit_axis<double>(11);
  top_all_explicit_axis<double>(11, 0);  // unsorted
}

template <typename T>
static void top_all_explicit_axis_1D_input(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f, 285.0f, 527.0f, 862.0f};
  std::vector<int64_t> input_dimensions = {13};
  std::vector<T> expected_vals = {983.0f, 978.0f, 971.0f, 862.0f, 723.0f, 695.0f, 531.0f, 527.0f, 483.0f, 285.0f, 247.0f, 242.0f, 93.0f};
  std::vector<int64_t> expected_indices = {7, 3, 2, 12, 9, 1, 8, 11, 4, 10, 5, 6, 0};
  std::vector<int64_t> expected_dimensions = {13};
  int64_t axis = 0;
  RunTest(opset_version, 13, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, TopAllExplicitAxis1DInputLargestElements) {
  top_all_explicit_axis_1D_input<float>(10);
  top_all_explicit_axis_1D_input<float>(11);
  top_all_explicit_axis_1D_input<float>(11, 0);  // unsorted
  top_all_explicit_axis_1D_input<double>(10);
  top_all_explicit_axis_1D_input<double>(11);
  top_all_explicit_axis_1D_input<double>(11, 0);  // unsorted
}

template <typename T>
static void top_2_explicit_axis_1D_large_input(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f,
                               93.0f, 695.0f, 971.0f, 978.0f, 483.0f, 247.0f, 242.0f, 983.0f, 531.0f, 723.0f};

  std::vector<int64_t> input_dimensions = {100};
  std::vector<T> expected_vals = {983.0f, 983.0f};
  std::vector<int64_t> expected_indices = {7, 17};
  std::vector<int64_t> expected_dimensions = {2};
  int64_t axis = 0;
  RunTest(opset_version, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, TopAllExplicitAxis1DLargeInputLargestElements) {
  top_2_explicit_axis_1D_large_input<float>(10);
  top_2_explicit_axis_1D_large_input<float>(11);
  top_2_explicit_axis_1D_large_input<float>(11, 0);  // unsorted
  top_2_explicit_axis_1D_large_input<double>(10);
  top_2_explicit_axis_1D_large_input<double>(11);
  top_2_explicit_axis_1D_large_input<double>(11, 0);  // unsorted
}

template <typename T>
static void top_1_explicit_axis_MultiD_input(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  std::vector<int64_t> input_dimensions = {2, 2, 2};
  std::vector<T> expected_vals = {3, 4, 7, 8};
  std::vector<int64_t> expected_indices = {1, 1, 1, 1};
  std::vector<int64_t> expected_dimensions = {2, 1, 2};
  int64_t axis = 1;
  RunTest(opset_version, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 1, sorted);
}

TEST(TopKOperator, Top1ExplicitAxisMultiDInputLargestElements) {
  top_1_explicit_axis_MultiD_input<float>(10);
  top_1_explicit_axis_MultiD_input<float>(11);
  top_1_explicit_axis_MultiD_input<float>(11, 0);  // unsorted
  top_1_explicit_axis_MultiD_input<double>(10);
  top_1_explicit_axis_MultiD_input<double>(11);
  top_1_explicit_axis_MultiD_input<double>(11, 0);  // unsorted
}

template <typename T>
static void top_2_default_axis_smallest(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.4f, 0.2f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<T> expected_vals = {0.1f, 0.2f, 0.1f, 0.2f};
  std::vector<int64_t> expected_indices = {0, 2, 0, 3};
  std::vector<int64_t> expected_dimensions = {2, 2};
  int64_t axis = -1;
  RunTest(opset_version, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 0, sorted);
}

TEST(TopKOperator, Top2DefaultAxisSmallestElements) {
  top_2_default_axis_smallest<float>(11);
  top_2_default_axis_smallest<float>(11, 0);  // unsorted
  top_2_default_axis_smallest<double>(11);
  top_2_default_axis_smallest<double>(11, 0);  // unsorted
}

template <typename T>
static void top_3_explicit_axis_smallest(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {0.1f, 0.3f, 0.2f, 0.4f, 0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<T> expected_vals = {0.1f, 0.2f, 0.1f, 0.3f, 0.2f, 0.3f};
  std::vector<int64_t> expected_indices = {0, 3, 2, 0, 1, 2};
  std::vector<int64_t> expected_dimensions = {3, 2};
  int64_t axis = 0;
  RunTest(opset_version, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 0, sorted);
}

TEST(TopKOperator, Top3ExplicitAxisSmallestElements) {
  top_3_explicit_axis_smallest<float>(11);
  top_3_explicit_axis_smallest<float>(11, 0);  // unsorted
  top_3_explicit_axis_smallest<double>(11);
  top_3_explicit_axis_smallest<double>(11, 0);  // unsorted
}

template <typename T>
static void top_3_explicit_aix_infinity(int opset_version, bool positive) {
  T inf = positive ? std::numeric_limits<T>::infinity() : -std::numeric_limits<T>::infinity();
  std::vector<T> input_vals = {inf, inf, inf, inf, inf, inf, inf, inf};
  std::vector<int64_t> input_dimensions = {4, 2};
  std::vector<T> expected_vals = {inf, inf, inf, inf, inf, inf};
  std::vector<int64_t> expected_indices = {0, 0, 1, 1, 2, 2};
  std::vector<int64_t> expected_dimensions = {3, 2};
  int64_t axis = 0;
  RunTest(opset_version, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, true, axis, 0, 1);
}

TEST(TopKOperator, Top3ExplicitAxisInfinity) {
  top_3_explicit_aix_infinity<float>(11, true);
  top_3_explicit_aix_infinity<float>(11, false);
  top_3_explicit_aix_infinity<double>(11, true);
  top_3_explicit_aix_infinity<double>(11, false);
}

template <typename T>
static void RunCpuTopK(int opset_version, int64_t k, int64_t largest, const std::vector<T>& input_vals,
                       const std::vector<T>& expected_vals, const std::vector<int64_t>& expected_indices) {
  OpTester test("TopK", opset_version);
  if (largest != 1) {
    test.AddAttribute("largest", largest);
  }
  test.AddInput<T>("X", {static_cast<int64_t>(input_vals.size())}, input_vals);
  test.AddInput<int64_t>("K", {1}, {k});
  test.AddOutput<T>("Values", {k}, expected_vals);
  test.AddOutput<int64_t>("Indices", {k}, expected_indices);
  test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
}

// NaN ranks above every other value, as in the CUDA kernel. k = 1 uses the linear scan, k = 3 the heap and
// k = 6 and k = 8 nth_element.
template <typename T>
static void top_k_nan_is_largest(int opset_version) {
  const T nan = std::numeric_limits<T>::quiet_NaN();
  const std::vector<T> input_vals = {1, nan, 3, 2, nan, -1, 5, 0};
  RunCpuTopK<T>(opset_version, 1, 1, input_vals, {nan}, {1});
  RunCpuTopK<T>(opset_version, 3, 1, input_vals, {nan, nan, 5}, {1, 4, 6});
  RunCpuTopK<T>(opset_version, 6, 1, input_vals, {nan, nan, 5, 3, 2, 1}, {1, 4, 6, 2, 3, 0});
  RunCpuTopK<T>(opset_version, 1, 0, input_vals, {-1}, {5});
  RunCpuTopK<T>(opset_version, 3, 0, input_vals, {-1, 0, 1}, {5, 7, 0});
  RunCpuTopK<T>(opset_version, 8, 0, input_vals, {-1, 0, 1, 2, 3, 5, nan, nan}, {5, 7, 0, 3, 2, 6, 1, 4});
}

TEST(TopKOperator, NaNIsLargest) {
  top_k_nan_is_largest<float>(11);
  top_k_nan_is_largest<double>(11);
  top_k_nan_is_largest<float>(24);
}

template <typename T>
static void top_1_explicit_axis_MultiD_input_smallest(int opset_version, int64_t sorted = 1) {
  std::vector<T> input_vals = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int64_t> input_dimensions = {2, 2, 2};
  std::vector<T> expected_vals = {1, 2, 5, 6};
  std::vector<int64_t> expected_indices = {0, 0, 0, 0};
  std::vector<int64_t> expected_dimensions = {2, 1, 2};
  int64_t axis = 1;
  RunTest(opset_version, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis, 0, sorted);
}

TEST(TopKOperator, Top1ExplicitAxisMultiDInputSmallestElements) {
  top_1_explicit_axis_MultiD_input_smallest<float>(11);
  top_1_explicit_axis_MultiD_input_smallest<float>(11, 0);  // unsorted
  top_1_explicit_axis_MultiD_input_smallest<double>(11);
  top_1_explicit_axis_MultiD_input_smallest<double>(11, 0);  // unsorted
  top_1_explicit_axis_MultiD_input_smallest<int32_t>(11);
  top_1_explicit_axis_MultiD_input_smallest<int32_t>(11, 0);  // unsorted
  top_1_explicit_axis_MultiD_input_smallest<int64_t>(11);
  top_1_explicit_axis_MultiD_input_smallest<int64_t>(11, 0);  // unsorted
  top_1_explicit_axis_MultiD_input_smallest<int8_t>(11);
  top_1_explicit_axis_MultiD_input_smallest<int8_t>(11, 0);  // unsorted
  top_1_explicit_axis_MultiD_input_smallest<int16_t>(11);
  top_1_explicit_axis_MultiD_input_smallest<int16_t>(11, 0);  // unsorted
  top_1_explicit_axis_MultiD_input_smallest<uint8_t>(11);
  top_1_explicit_axis_MultiD_input_smallest<uint8_t>(11, 0);  // unsorted
}

// test path where SelectTopK is used (select using std::nth_element)
// we use a custom path for n=1, and priority queue based implementation if
//   bool use_priority_queue = k != 1 && (k < 4 || (std::log2(k) / std::log2(n)) < 0.725);
// so easiest way to test is for k to be 4 and n to be a little larger
TEST(TopKOperator, NthElement) {
  std::vector<float> input_vals = {10.0f, 8.0f, 7.0f, 4.0f, 5.0f, 6.0f};
  std::vector<int64_t> input_dimensions = {6};
  std::vector<float> expected_vals = {10.0f, 8.0f, 7.0f, 6.0f};
  std::vector<int64_t> expected_indices = {0, 1, 2, 5};
  std::vector<int64_t> expected_dimensions = {4};
  RunTest(11, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, NthElement_double) {
  std::vector<double> input_vals = {10.0f, 8.0f, 7.0f, 4.0f, 5.0f, 6.0f};
  std::vector<int64_t> input_dimensions = {6};
  std::vector<double> expected_vals = {10.0f, 8.0f, 7.0f, 6.0f};
  std::vector<int64_t> expected_indices = {0, 1, 2, 5};
  std::vector<int64_t> expected_dimensions = {4};
  RunTest(11, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, NthElementHalf) {
  if (!HasCudaEnvironment(600)) {
    return;
  }

  std::vector<float> input_vals_f = {10.0f, 8.0f, 7.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> expected_vals_f = {10.0f, 8.0f, 7.0f, 6.0f};
  std::vector<MLFloat16> input_vals(6);
  std::vector<MLFloat16> expected_vals(4);
  ConvertFloatToMLFloat16(input_vals_f.data(), input_vals.data(), 6);
  ConvertFloatToMLFloat16(expected_vals_f.data(), expected_vals.data(), 4);
  std::vector<int64_t> input_dimensions = {6};
  std::vector<int64_t> expected_indices = {0, 1, 2, 5};
  std::vector<int64_t> expected_dimensions = {4};
  RunTest(11, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, NthElementHalf_NegtiveVals) {
  if (!HasCudaEnvironment(600)) {
    return;
  }

  std::vector<float> input_vals_f = {10.0f, -8.0f, -7.0f, -4.0f, -5.0f, -6.0f};
  std::vector<float> expected_vals_f = {10.0f, -4.0f, -5.0f, -6.0f};
  std::vector<MLFloat16> input_vals(6);
  std::vector<MLFloat16> expected_vals(4);
  ConvertFloatToMLFloat16(input_vals_f.data(), input_vals.data(), 6);
  ConvertFloatToMLFloat16(expected_vals_f.data(), expected_vals.data(), 4);
  std::vector<int64_t> input_dimensions = {6};
  std::vector<int64_t> expected_indices = {0, 3, 4, 5};
  std::vector<int64_t> expected_dimensions = {4};
  RunTest(11, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, NthElementBFloat16) {
  if (!CudaHasBF16Support()) {
    return;
  }

  std::vector<float> input_vals_f = {10.0f, 8.0f, 7.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> expected_vals_f = {10.0f, 8.0f, 7.0f, 6.0f};
  std::vector<BFloat16> input_vals = FloatsToBFloat16s(input_vals_f);
  std::vector<BFloat16> expected_vals = FloatsToBFloat16s(expected_vals_f);
  std::vector<int64_t> input_dimensions = {6};
  std::vector<int64_t> expected_indices = {0, 1, 2, 5};
  std::vector<int64_t> expected_dimensions = {4};
  RunTest(24, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, NthElementBFloat16_NegativeVals) {
  if (!CudaHasBF16Support()) {
    return;
  }

  std::vector<float> input_vals_f = {10.0f, -8.0f, -7.0f, -4.0f, -5.0f, -6.0f};
  std::vector<float> expected_vals_f = {10.0f, -4.0f, -5.0f, -6.0f};
  std::vector<BFloat16> input_vals = FloatsToBFloat16s(input_vals_f);
  std::vector<BFloat16> expected_vals = FloatsToBFloat16s(expected_vals_f);
  std::vector<int64_t> input_dimensions = {6};
  std::vector<int64_t> expected_indices = {0, 3, 4, 5};
  std::vector<int64_t> expected_dimensions = {4};
  RunTest(24, 4, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopKBFloat16_2D) {
  if (!CudaHasBF16Support()) {
    return;
  }

  std::vector<float> input_vals_f = {0.1f, 0.3f, 0.2f, 0.4f,
                                     0.1f, 0.3f, 0.3f, 0.2f};
  std::vector<float> expected_vals_f = {0.4f, 0.3f,
                                        0.3f, 0.3f};
  std::vector<BFloat16> input_vals = FloatsToBFloat16s(input_vals_f);
  std::vector<BFloat16> expected_vals = FloatsToBFloat16s(expected_vals_f);
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<int64_t> expected_indices = {3, 1,
                                           1, 2};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(24, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

// test dimension in range (GridDim::maxThreadsPerBlock, GridDim::maxThreadsPerBlock * 2], ie. [257, 512]
TEST(TopKOperator, SmallArrayTopKSorted) {
  std::vector<float> input_vals(400, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {400};
  std::vector<float> expected_vals(400, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 0.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(400, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 0);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {400};
  RunTest(11, 400, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, -1, 1, 1);
}

TEST(TopKOperator, SmallArrayTopKSorted_double) {
  std::vector<double> input_vals(400, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {400};
  std::vector<double> expected_vals(400, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 0.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(400, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 0);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {400};
  RunTest(11, 400, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, -1, 1, 1);
}

TEST(TopKOperator, MediumArrayTopKSorted) {
  std::vector<float> input_vals(1000, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {1000};
  std::vector<float> expected_vals(100, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 900.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(100, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 900);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {100};
  RunTest(11, 100, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, 0, 1, 1);
}

TEST(TopKOperator, MediumArrayTopKSorted_double) {
  std::vector<double> input_vals(1000, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {1000};
  std::vector<double> expected_vals(100, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 900.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(100, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 900);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {100};
  RunTest(11, 100, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, 0, 1, 1);
}

TEST(TopKOperator, BigArrayTopKSorted) {
  std::vector<float> input_vals(10000, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {10000};
  std::vector<float> expected_vals(1000, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 9000.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(1000, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 9000);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {1000};
  RunTest(11, 1000, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, 0, 1, 1);
}

TEST(TopKOperator, BigArrayTopKSorted_double) {
  std::vector<double> input_vals(10000, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {10000};
  std::vector<double> expected_vals(1000, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 9000.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(1000, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 9000);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {1000};
  RunTest(11, 1000, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, 0, 1, 1);
}

TEST(TopKOperator, BigArrayBigTopKSorted) {
  std::vector<float> input_vals(10000, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {10000};
  std::vector<float> expected_vals(9000, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 1000.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(9000, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 1000);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {9000};
  RunTest(11, 9000, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, 0, 1, 1);
}

TEST(TopKOperator, BigArrayBigTopKSorted_double) {
  std::vector<double> input_vals(10000, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);
  std::vector<int64_t> input_dimensions = {10000};
  std::vector<double> expected_vals(9000, 0.0f);
  std::iota(expected_vals.begin(), expected_vals.end(), 1000.0f);
  std::reverse(expected_vals.begin(), expected_vals.end());
  std::vector<int64_t> expected_indices(9000, 0);
  std::iota(expected_indices.begin(), expected_indices.end(), 1000);
  std::reverse(expected_indices.begin(), expected_indices.end());
  std::vector<int64_t> expected_dimensions = {9000};
  RunTest(11, 9000, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, 0, 1, 1);
}

template <typename T>
static void top_3_all_same(int opset_version, int64_t largest = 1) {
  // whether it's largest or smallest we should pick the first instance/s of a number if there are multiple
  std::vector<T> input_vals = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<T> expected_vals = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
  std::vector<int64_t> expected_indices = {0, 1, 2, 0, 1, 2};
  std::vector<int64_t> expected_dimensions = {2, 3};
  RunTest(opset_version, 3, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, -1, largest);
}

TEST(TopKOperator, Top3AllSame) {
  top_3_all_same<float>(10);
  top_3_all_same<float>(11);
  top_3_all_same<float>(10, 0);  // smallest
  top_3_explicit_axis<float>(11, 0);
  top_3_all_same<double>(10);
  top_3_all_same<double>(11);
  top_3_all_same<double>(10, 0);  // smallest
  top_3_explicit_axis<double>(11, 0);
}

#ifdef USE_CUDA
template <typename T>
static void RunRadixTopKTieCases() {
  constexpr int64_t dimension = 1000;
  for (int64_t largest : {0, 1}) {
    const T sign = largest ? T(1) : T(-1);
    std::vector<T> input_vals(dimension * 2, T(0));
    input_vals[600 * 2] = sign * T(7);
    input_vals[900 * 2 + 1] = sign * T(7);
    for (int64_t index : {3, 300, 515, 777, 901, 950}) {
      input_vals[index * 2] = sign * T(6);
    }
    for (int64_t index : {2, 258, 514, 770}) {
      input_vals[index * 2 + 1] = sign * T(6);
    }
    for (int64_t sorted : {0, 1}) {
      SCOPED_TRACE("largest=" + std::to_string(largest) + ", sorted=" + std::to_string(sorted));
      RunTest<T>(11, 3, input_vals, {dimension, 2},
                 {sign * T(7), sign * T(7), sign * T(6), sign * T(6), sign * T(6), sign * T(6)},
                 {600, 900, 3, 2, 300, 258}, {3, 2}, false, 0, largest, sorted,
                 OpTester::ExpectResult::kExpectSuccess, "", true);
    }
  }
}

TEST(TopKOperator, RadixTiesAtCutoff) {
  RunRadixTopKTieCases<float>();
  RunRadixTopKTieCases<int32_t>();
}

TEST(TopKOperator, RadixSortedTiesAcrossItemsPerThread) {
  constexpr int64_t dimension = 2300;
  const std::vector<int32_t> input_vals(dimension, 1);
  for (int64_t k : {300, 513, 1025, 2049}) {
    std::vector<int64_t> expected_indices(k);
    std::iota(expected_indices.begin(), expected_indices.end(), 0);
    for (int64_t largest : {0, 1}) {
      SCOPED_TRACE("k=" + std::to_string(k) + ", largest=" + std::to_string(largest));
      RunTest<int32_t>(11, k, input_vals, {dimension, 1}, std::vector<int32_t>(k, 1),
                       expected_indices, {k, 1}, false, 0, largest, 1,
                       OpTester::ExpectResult::kExpectSuccess, "", true);
    }
  }
}

TEST(TopKOperator, RadixNaNIsNotEqualToCutoff) {
  std::vector<float> input_vals(300, 0.0f);
  input_vals[1] = std::numeric_limits<float>::quiet_NaN();
  input_vals[256] = -1.0f;
  RunTest<float>(11, 1, input_vals, {300, 1}, {-1.0f}, {256}, {1, 1}, false, 0, 0, 0,
                 OpTester::ExpectResult::kExpectSuccess, "", true);
}

// Compares RadixTopK with a stable sort that ranks NaN, whatever its sign, above every other value.
template <typename T>
static void RunRadixTopKReferenceCases(const std::vector<T>& input_vals, const std::vector<int64_t>& ks,
                                       int opset_version = 11) {
  const int64_t dimension = static_cast<int64_t>(input_vals.size());
  const auto less = [&input_vals](int64_t i, int64_t j) {
    const double x = static_cast<double>(input_vals[i]);
    const double y = static_cast<double>(input_vals[j]);
    return x < y || (!std::isnan(x) && std::isnan(y));
  };
  for (int64_t largest : {0, 1}) {
    std::vector<int64_t> ranking(dimension);
    std::iota(ranking.begin(), ranking.end(), 0);
    std::stable_sort(ranking.begin(), ranking.end(),
                     [&](int64_t i, int64_t j) { return largest ? less(j, i) : less(i, j); });
    for (int64_t k : ks) {
      for (int64_t sorted : {0, 1}) {
        SCOPED_TRACE("k=" + std::to_string(k) + ", largest=" + std::to_string(largest) +
                     ", sorted=" + std::to_string(sorted));
        std::vector<int64_t> expected_indices(ranking.begin(), ranking.begin() + k);
        OpTester test("TopK", opset_version);
        test.AddAttribute<int64_t>("axis", 0);
        test.AddAttribute("largest", largest);
        test.AddAttribute("sorted", sorted);
        test.AddInput<T>("X", {dimension, 1}, input_vals);
        test.AddInput<int64_t>("K", {1}, {k});
        test.AddOutput<T>("Values", {k, 1}, std::vector<T>(k));
        test.AddOutput<int64_t>("Indices", {k, 1}, expected_indices);
        test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string& /*provider_type*/) {
          const auto* values = fetches[0].Get<Tensor>().Data<T>();
          const auto* indices = fetches[1].Get<Tensor>().Data<int64_t>();
          std::vector<int64_t> actual_indices(indices, indices + k);
          if (sorted == 0) {  // the output order is unspecified
            std::sort(actual_indices.begin(), actual_indices.end());
            std::sort(expected_indices.begin(), expected_indices.end());
          }
          ASSERT_EQ(actual_indices, expected_indices);
          for (int64_t i = 0; i < k; ++i) {
            EXPECT_EQ(std::memcmp(&values[i], &input_vals[indices[i]], sizeof(T)), 0) << "i:" << i;
          }
        });
        SessionOptions session_options;
        ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
        test.Config(session_options).ConfigEp(DefaultCudaExecutionProvider()).RunWithConfig();
      }
    }
  }
}

template <typename T>
static void RunRadixTopKSpecialValueCases(int opset_version = 11) {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();
  // The cutoff falls on NaN, -inf, +inf or zeros of both signs.
  const std::vector<float> values = {-1.0f, nan, 0.0f, -inf, 1.0f, -0.0f, inf, -nan};
  std::vector<T> input_vals(300);
  for (size_t i = 0; i < input_vals.size(); ++i) {
    input_vals[i] = static_cast<T>(values[i % values.size()]);
  }
  RunRadixTopKReferenceCases<T>(input_vals, {30, 100, 150, 299}, opset_version);

  // Fewer than k values, or no value, are not NaN.
  std::fill(input_vals.begin(), input_vals.end(), static_cast<T>(nan));
  RunRadixTopKReferenceCases<T>(input_vals, {4}, opset_version);
  input_vals[7] = static_cast<T>(2.0f);
  input_vals[260] = static_cast<T>(-3.0f);
  RunRadixTopKReferenceCases<T>(input_vals, {4}, opset_version);
}

TEST(TopKOperator, RadixSpecialValues) {
  RunRadixTopKSpecialValueCases<float>();
  RunRadixTopKSpecialValueCases<double>();
  RunRadixTopKSpecialValueCases<MLFloat16>();
  if (CudaHasBF16Support()) {
    RunRadixTopKSpecialValueCases<BFloat16>(24);
  }
}

TEST(TopKOperator, RadixLowestInteger) {
  std::vector<int8_t> input_vals(300, 1);
  input_vals[3] = input_vals[270] = std::numeric_limits<int8_t>::lowest();
  input_vals[100] = -127;
  RunRadixTopKReferenceCases<int8_t>(input_vals, {1, 2, 3, 299});
}

template <typename T>
static void RunStableHybridTopKCases(int opset_version,
                                     const std::initializer_list<std::pair<int64_t, int64_t>>& cases) {
  for (const auto& [dimension, k] : cases) {
    std::vector<T> input_vals(dimension, T(1.0f));
    std::vector<T> expected_vals(k, T(1.0f));
    std::vector<int64_t> expected_indices(k);
    std::iota(expected_indices.begin(), expected_indices.end(), 0);
    SCOPED_TRACE("opset=" + std::to_string(opset_version) +
                 ", dimension=" + std::to_string(dimension) + ", k=" + std::to_string(k));
    RunTest(opset_version, k, input_vals, {1, dimension}, expected_vals, expected_indices, {1, k}, false,
            -1, 1, 1, OpTester::ExpectResult::kExpectSuccess, "", true);
  }
}

TEST(TopKOperator, StableHybridLargeLastAxis) {
  RunStableHybridTopKCases<float>(11, {{5000, 4},
                                       {5000, 5},
                                       {30000, 16},
                                       {30000, 17},
                                       {60000, 32},
                                       {120000, 33},
                                       {120000, 64},
                                       {248320, 65},
                                       {248320, 128},
                                       {500000, 129},
                                       {500000, 256},
                                       {248320, 16}});
}

TEST(TopKOperator, StableHybridHalfLargeLastAxis) {
  RunStableHybridTopKCases<MLFloat16>(11, {{248320, 16}, {248320, 65}, {500000, 256}});
}

TEST(TopKOperator, StableHybridBFloat16LargeLastAxis) {
  RunStableHybridTopKCases<BFloat16>(24, {{248320, 16}, {248320, 65}, {500000, 256}});
}

static float TopKValueAsFloat(float value) { return value; }
static float TopKValueAsFloat(MLFloat16 value) { return value.ToFloat(); }

template <typename T>
static void RunExactCudaTopKCase(const std::vector<T>& input_vals,
                                 const std::vector<T>& expected_vals,
                                 const std::vector<int64_t>& expected_indices,
                                 int64_t sorted = 1,
                                 bool check_zero_sign = false,
                                 int64_t largest = 1) {
  const int64_t dimension = static_cast<int64_t>(input_vals.size());
  const int64_t k = static_cast<int64_t>(expected_vals.size());
  OpTester test("TopK", 11);
  if (sorted == 0) {
    test.AddAttribute("sorted", sorted);
  }
  if (largest == 0) {
    test.AddAttribute("largest", largest);
  }
  test.AddInput<T>("X", {1, dimension}, input_vals);
  test.AddInput<int64_t>("K", {1}, {k});
  test.AddOutput<T>("Values", {1, k}, expected_vals);
  test.AddOutput<int64_t>("Indices", {1, k}, expected_indices);
  test.SetCustomOutputVerifier(
      [expected_vals, expected_indices, check_zero_sign, dimension](const std::vector<OrtValue>& fetches,
                                                                    const std::string& /*provider_type*/) {
        ASSERT_EQ(fetches.size(), 2u);
        const auto* values = fetches[0].Get<Tensor>().Data<T>();
        const auto* indices = fetches[1].Get<Tensor>().Data<int64_t>();
        for (size_t i = 0; i < expected_vals.size(); ++i) {
          const float value = TopKValueAsFloat(values[i]);
          const float expected_value = TopKValueAsFloat(expected_vals[i]);
          if (std::isnan(expected_value)) {
            EXPECT_TRUE(std::isnan(value));
          } else {
            EXPECT_EQ(value, expected_value);
          }
          EXPECT_EQ(indices[i], expected_indices[i]);
          EXPECT_GE(indices[i], 0);
          EXPECT_LT(indices[i], dimension);
          for (size_t j = 0; j < i; ++j) {
            EXPECT_NE(indices[i], indices[j]);
          }
          if (check_zero_sign) {
            EXPECT_EQ(std::signbit(value), std::signbit(expected_value));
          }
        }
      });

  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options).ConfigEp(DefaultCudaExecutionProvider()).RunWithConfig();
}

static void RunScatteredCudaTopKCase(int64_t dimension,
                                     const std::vector<int64_t>& expected_indices) {
  std::vector<float> input_vals(dimension, -1000.0f);
  std::vector<float> expected_vals(expected_indices.size());
  for (size_t i = 0; i < expected_indices.size(); ++i) {
    expected_vals[i] = 100.0f - static_cast<float>(i);
    input_vals[expected_indices[i]] = expected_vals[i];
  }
  RunExactCudaTopKCase(input_vals, expected_vals, expected_indices);
}

TEST(TopKOperator, HybridScatteredWinners) {
  RunScatteredCudaTopKCase(20000, {19999, 17, 4095, 8193, 12001, 2000, 16000, 6001});
}

TEST(TopKOperator, HybridNaNUsesStablePackedOrdering) {
  constexpr int64_t dimension = 248320;
  constexpr int64_t k = 8;
  constexpr int64_t nan_index = 12345;
  std::vector<float> input_vals(dimension);
  for (int64_t i = 0; i < dimension; ++i) {
    input_vals[i] = static_cast<float>(i % 201 - 100);
  }
  input_vals[nan_index] = std::numeric_limits<float>::quiet_NaN();

  RunExactCudaTopKCase(input_vals,
                       {std::numeric_limits<float>::quiet_NaN(), 100.0f, 100.0f, 100.0f,
                        100.0f, 100.0f, 100.0f, 100.0f},
                       {nan_index, 200, 401, 602, 803, 1004, 1205, 1406});

  const float negative_nan = -std::numeric_limits<float>::quiet_NaN();
  std::fill(input_vals.begin(), input_vals.end(), negative_nan);
  RunExactCudaTopKCase(input_vals, std::vector<float>(k, negative_nan), {0, 1, 2, 3, 4, 5, 6, 7});
}

TEST(TopKOperator, SmallKScatteredWinners) {
  RunScatteredCudaTopKCase(50000, {17, 17000, 33000, 49999});
}

// The large values all land on 31 of each block's 256 threads, so the 32nd largest per-thread maximum bounds nothing and
// an eighth of the elements pass it. The CUDA small-K kernel has to reduce them before they overflow its buffer: once or
// twice in a random order, and after every chunk of elements if they rise along its scan. sorted = 0 keeps HybridTopK,
// which is preferred for one row, from taking the case; the small-K kernel returns the values in order either way.
template <typename T>
static void RunTopKCasesWithWinnersOnFewThreads() {
  constexpr int64_t k = 32;
  // One block, and the maximum of 64 blocks, each with four times as many elements.
  for (int64_t dimension : {int64_t{1} << 14, int64_t{1} << 22}) {
    for (bool rising : {false, true}) {
      SCOPED_TRACE(testing::Message() << "dimension=" << dimension << " rising=" << rising);
      std::vector<T> input_vals(dimension);
      for (int64_t i = 0; i < dimension; ++i) {
        const int64_t rank = rising ? i : (i * 7919) % dimension;  // each integer below dimension once
        const float offset = 20000.0f * static_cast<float>(rank) / static_cast<float>(dimension);
        const int64_t thread = i / static_cast<int64_t>(16 / sizeof(T)) % 256;
        input_vals[i] = static_cast<T>(thread < 31 ? 20000.0f + offset : -offset);
      }
      std::vector<int64_t> expected_indices(dimension);
      std::iota(expected_indices.begin(), expected_indices.end(), 0);
      std::partial_sort(expected_indices.begin(), expected_indices.begin() + k, expected_indices.end(),
                        [&](int64_t a, int64_t b) {
                          const float value_a = TopKValueAsFloat(input_vals[a]);
                          const float value_b = TopKValueAsFloat(input_vals[b]);
                          return value_a != value_b ? value_a > value_b : a < b;
                        });
      expected_indices.resize(k);
      std::vector<T> expected_vals;
      for (int64_t index : expected_indices) expected_vals.push_back(input_vals[index]);
      RunExactCudaTopKCase(input_vals, expected_vals, expected_indices, /*sorted=*/0);
    }
  }
}

TEST(TopKOperator, SmallKWinnersOnFewThreads) {
  RunTopKCasesWithWinnersOnFewThreads<float>();
}

TEST(TopKOperator, SmallKHalfWinnersOnFewThreads) {
  RunTopKCasesWithWinnersOnFewThreads<MLFloat16>();
}

// 64 blocks, the most one row gets: the final pass of the CUDA small-K kernel merges their K-element lists one by one
// for a large K and packs several into a load for a small one.
TEST(TopKOperator, SmallKAtMaximumBlockCount) {
  constexpr int64_t dimension = 1 << 20;
  std::vector<float> input_vals(dimension);
  for (int64_t i = 0; i < dimension; ++i) {
    input_vals[i] = static_cast<float>((i * 7919) % dimension);  // each integer below dimension once
  }
  for (int64_t largest : {1, 0}) {
    std::vector<int64_t> order(32);
    for (int64_t i = 0; i < dimension; ++i) {
      const int64_t value = static_cast<int64_t>(input_vals[i]);
      const int64_t rank = largest ? dimension - 1 - value : value;
      if (rank < 32) order[rank] = i;
    }
    for (int64_t k : {1, 2, 4, 5, 8, 9, 32}) {
      SCOPED_TRACE(testing::Message() << "largest=" << largest << " k=" << k);
      const std::vector<int64_t> expected_indices(order.begin(), order.begin() + k);
      std::vector<float> expected_vals(k);
      for (int64_t i = 0; i < k; ++i) expected_vals[i] = input_vals[expected_indices[i]];
      RunExactCudaTopKCase(input_vals, expected_vals, expected_indices, /*sorted=*/0, /*check_zero_sign=*/false,
                           largest);
    }
  }
}

TEST(TopKOperator, SmallKUnsortedUsesValueOrder) {
  constexpr int64_t dimension = 5000;
  std::vector<float> input_vals(dimension, -1000.0f);
  input_vals[4000] = 7.0f;
  input_vals[1000] = 10.0f;
  input_vals[3000] = 8.0f;
  input_vals[2000] = 9.0f;
  RunExactCudaTopKCase(input_vals, {10.0f, 9.0f, 8.0f, 7.0f}, {1000, 2000, 3000, 4000}, 0);
}

TEST(TopKOperator, StableSmallKBFloat16Smallest) {
  constexpr int64_t dimension = 5000;
  constexpr int64_t k = 16;
  std::vector<BFloat16> input_vals(dimension, BFloat16(1.0f));
  std::vector<BFloat16> expected_vals(k, BFloat16(1.0f));
  std::vector<int64_t> expected_indices(k);
  std::iota(expected_indices.begin(), expected_indices.end(), 0);
  RunTest(24, k, input_vals, {1, dimension}, expected_vals, expected_indices, {1, k}, false,
          -1, 0, 1, OpTester::ExpectResult::kExpectSuccess, "", true);
}

static void RunStableSignedZeroTopKCase(int64_t dimension, int64_t k, int64_t largest) {
  std::vector<float> input_vals(dimension, largest == 1 ? -1.0f : 1.0f);
  for (int64_t i = 0; i < 2 * k; ++i) {
    input_vals[i] = i % 2 == 0 ? -0.0f : 0.0f;
  }
  std::vector<float> expected_vals(input_vals.begin(), input_vals.begin() + k);
  std::vector<int64_t> expected_indices(k);
  std::iota(expected_indices.begin(), expected_indices.end(), 0);
  RunExactCudaTopKCase(input_vals, expected_vals, expected_indices, 1, true, largest);
}

TEST(TopKOperator, StableHybridSignedZero) {
  RunStableSignedZeroTopKCase(8192, 8, 1);
}

TEST(TopKOperator, StableSmallKSignedZero) {
  RunStableSignedZeroTopKCase(5000, 16, 1);
  RunStableSignedZeroTopKCase(5000, 16, 0);
}

TEST(TopKOperator, StableSmallAxisSignedZero) {
  RunStableSignedZeroTopKCase(16, 3, 1);
  RunStableSignedZeroTopKCase(16, 3, 0);
}

static void RunSmallAxisUnsortedCase(int64_t largest, const std::vector<int64_t>& expected_indices) {
  const std::vector<float> input_vals = {3.0f, 5.0f, 1.0f, 4.0f, 2.0f};
  const int64_t k = static_cast<int64_t>(expected_indices.size());
  std::vector<float> expected_vals;
  for (int64_t index : expected_indices) {
    expected_vals.push_back(input_vals[index]);
  }

  OpTester test("TopK", 11);
  test.AddAttribute<int64_t>("sorted", 0);
  test.AddAttribute("largest", largest);
  test.AddInput<float>("X", {1, 5}, input_vals);
  test.AddInput<int64_t>("K", {1}, {k});
  test.AddOutput<float>("Values", {1, k}, expected_vals);
  test.AddOutput<int64_t>("Indices", {1, k}, expected_indices);
  test.SetCustomOutputVerifier(
      [input_vals, expected_indices](const std::vector<OrtValue>& fetches, const std::string& /*provider_type*/) {
        ASSERT_EQ(fetches.size(), 2u);
        const auto values = fetches[0].Get<Tensor>().DataAsSpan<float>();
        const auto indices = fetches[1].Get<Tensor>().DataAsSpan<int64_t>();
        ASSERT_THAT(std::vector<int64_t>(indices.begin(), indices.end()),
                    ::testing::UnorderedElementsAreArray(expected_indices));
        for (size_t i = 0; i < indices.size(); ++i) {
          EXPECT_EQ(values[i], input_vals[indices[i]]);
        }
      });

  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options).ConfigEp(DefaultCudaExecutionProvider()).RunWithConfig();
}

TEST(TopKOperator, SmallAxisUnsortedKeepsValueIndexPairs) {
  RunSmallAxisUnsortedCase(1, {1, 3, 0});
  RunSmallAxisUnsortedCase(0, {2, 4, 0});
}
#endif

template <typename T>
static void TestThreaded(int64_t k, int64_t n, int64_t batch_size) {
  std::vector<T> input_vals(n * batch_size, 0.0f);
  std::iota(input_vals.begin(), input_vals.end(), 0.0f);

  std::vector<int64_t> input_dimensions = {n, batch_size};

  std::vector<T> expected_vals(n * k, 0.0f);
  std::vector<int64_t> expected_indices(n * k, 0);
  std::vector<int64_t> expected_dimensions = {n, k};

  for (int64_t i = 0; i < n; ++i) {
    auto begin_batch_output = expected_vals.begin() + i * k;
    std::iota(begin_batch_output, begin_batch_output + k, static_cast<T>(((i + 1) * batch_size) - k));
    std::reverse(begin_batch_output, begin_batch_output + k);

    // indices are within the axis so don't need adjusting by the batch number
    auto begin_indices_output = expected_indices.begin() + i * k;
    std::iota(begin_indices_output, begin_indices_output + k, batch_size - k);
    std::reverse(begin_indices_output, begin_indices_output + k);
  }

  RunTest(11, k, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

// create input of 2x1000 and select 200 so 2 threads are needed based on there being 2 rows
// and sufficient items to process given this calculation:
//   int64_t threads_needed = static_cast<int64_t>(std::floor(input_shape.Size() * k / (128 * 1024)));
TEST(TopKOperator, PriorityQueueThreaded) {
  constexpr int64_t k = 200;
  constexpr int64_t n = 2;
  constexpr int64_t batch_size = 1000;
  TestThreaded<float>(k, n, batch_size);
  TestThreaded<double>(k, n, batch_size);
}

// create input of 2x500 and select 400 so 2 threads are needed based on there being 2 rows
// and sufficient items to process given this calculation:
//   int64_t threads_needed = static_cast<int64_t>(std::floor(input_shape.Size() * k / (128 * 1024)));
TEST(TopKOperator, SelectTopKThreaded) {
  constexpr int64_t k = 400;
  constexpr int64_t n = 2;
  constexpr int64_t batch_size = 500;
  TestThreaded<float>(k, n, batch_size);
  TestThreaded<double>(k, n, batch_size);
}

// Tests for INT8, INT16, UINT8 types (opset 11+)
TEST(TopKOperator, TopK_Int8) {
  std::vector<int8_t> input_vals = {10, 30, 20, 40, 10, 30, 40, 20};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<int8_t> expected_vals = {40, 30, 40, 30};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(11, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopK_Int8_Negative) {
  std::vector<int8_t> input_vals = {-10, -30, -20, -40, -10, -30, -40, -20};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<int8_t> expected_vals = {-10, -20, -10, -20};
  std::vector<int64_t> expected_indices = {0, 2, 0, 3};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(11, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopK_Int8_Smallest) {
  std::vector<int8_t> input_vals = {10, 30, 20, 40, 10, 30, 40, 20};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<int8_t> expected_vals = {10, 20, 10, 20};
  std::vector<int64_t> expected_indices = {0, 2, 0, 3};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(11, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, -1, 0);
}

TEST(TopKOperator, TopK_Int16) {
  std::vector<int16_t> input_vals = {100, 300, 200, 400, 100, 300, 400, 200};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<int16_t> expected_vals = {400, 300, 400, 300};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(11, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopK_Uint8) {
  std::vector<uint8_t> input_vals = {10, 30, 20, 40, 10, 30, 40, 20};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<uint8_t> expected_vals = {40, 30, 40, 30};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(11, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopK_Int8_ExplicitAxis) {
  std::vector<int8_t> input_vals = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int64_t> input_dimensions = {2, 2, 2};
  std::vector<int8_t> expected_vals = {3, 4, 7, 8};
  std::vector<int64_t> expected_indices = {1, 1, 1, 1};
  std::vector<int64_t> expected_dimensions = {2, 1, 2};
  int64_t axis = 1;
  RunTest(11, 1, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false, axis);
}

// Opset 24 tests for new types
TEST(TopKOperator, TopK_Int8_Opset24) {
  std::vector<int8_t> input_vals = {10, 30, 20, 40, 10, 30, 40, 20};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<int8_t> expected_vals = {40, 30, 40, 30};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(24, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

TEST(TopKOperator, TopK_Uint8_Opset24) {
  std::vector<uint8_t> input_vals = {10, 30, 20, 40, 10, 30, 40, 20};
  std::vector<int64_t> input_dimensions = {2, 4};
  std::vector<uint8_t> expected_vals = {40, 30, 40, 30};
  std::vector<int64_t> expected_indices = {3, 1, 2, 1};
  std::vector<int64_t> expected_dimensions = {2, 2};
  RunTest(24, 2, input_vals, input_dimensions, expected_vals, expected_indices, expected_dimensions, false);
}

}  // namespace test
}  // namespace onnxruntime
