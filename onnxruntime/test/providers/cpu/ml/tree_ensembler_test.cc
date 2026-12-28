// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <unordered_set>

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "core/framework/tensorprotoutils.h"
#include "core/platform/path_lib.h"
#include "core/providers/cpu/ml/tree_ensemble_common.h"

namespace onnxruntime {
namespace test {

static ONNX_NAMESPACE::TensorProto make_tensor(std::vector<double> array, std::string name) {
  ONNX_NAMESPACE::TensorProto array_as_tensor;
  array_as_tensor.set_name(name);
  array_as_tensor.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  array_as_tensor.add_dims(array.size());
  for (auto v : array) {
    array_as_tensor.add_double_data(v);
  }

  return array_as_tensor;
}

static ONNX_NAMESPACE::TensorProto make_tensor(std::vector<float> array, std::string name) {
  ONNX_NAMESPACE::TensorProto array_as_tensor;
  array_as_tensor.set_name(name);
  array_as_tensor.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  array_as_tensor.add_dims(array.size());
  for (auto v : array) {
    array_as_tensor.add_float_data(v);
  }

  return array_as_tensor;
}

static ONNX_NAMESPACE::TensorProto make_tensor(std::vector<uint8_t> array, std::string name) {
  ONNX_NAMESPACE::TensorProto array_as_tensor;
  array_as_tensor.set_name(name);
  array_as_tensor.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  array_as_tensor.add_dims(array.size());
  for (const auto v : array) {
    array_as_tensor.add_int32_data(v);
  }

  return array_as_tensor;
}

template <typename ThresholdType>
void TestCategorySetIdValidation() {
  EXPECT_EQ(ml::detail::ValidateCategorySetId(ThresholdType{0}, 2), 0U);
  EXPECT_EQ(ml::detail::ValidateCategorySetId(ThresholdType{1}, 2), 1U);

#if !defined(ORT_NO_EXCEPTIONS)
  for (ThresholdType invalid_id : {
           ThresholdType{-1},
           ThresholdType{0.5},
           ThresholdType{2},
           std::numeric_limits<ThresholdType>::infinity(),
           std::numeric_limits<ThresholdType>::quiet_NaN(),
       }) {
    EXPECT_THROW(ml::detail::ValidateCategorySetId(invalid_id, 2), OnnxRuntimeException);
  }

  const ThresholdType size_t_limit =
      std::ldexp(ThresholdType{1}, std::numeric_limits<size_t>::digits);
  EXPECT_THROW(
      ml::detail::ValidateCategorySetId(size_t_limit, std::numeric_limits<size_t>::max()),
      OnnxRuntimeException);
#endif
}

TEST(TreeEnsembleCommonTest, ValidatesFloatCategorySetIds) {
  TestCategorySetIdValidation<float>();
}

TEST(TreeEnsembleCommonTest, ValidatesDoubleCategorySetIds) {
  TestCategorySetIdValidation<double>();
}

TEST(TreeEnsembleCommonTest, FloatCategorySetCountDoesNotRoundDown) {
  constexpr size_t category_set_count = 16'777'217;
  constexpr float last_category_set_id = 16'777'216.0f;
  EXPECT_EQ(ml::detail::ValidateCategorySetId(last_category_set_id, category_set_count),
            category_set_count - 1);
#if !defined(ORT_NO_EXCEPTIONS)
  EXPECT_THROW(
      ml::detail::ValidateCategorySetId(last_category_set_id, category_set_count - 1),
      OnnxRuntimeException);
#endif
}

template <typename T>
void MultiplyUpdateArray(std::vector<T>& data, int n, T inc = 0) {
  std::vector<T> copy = data;
  data.resize(copy.size() * n);
  T cst = 0;
  for (int i = 0; i < n; ++i) {
    for (size_t j = 0; j < copy.size(); ++j) {
      data[j + i * copy.size()] = copy[j] + cst;
    }
    cst += inc;
  }
}

template <typename T>
void MultiplyUpdateChildnode(std::vector<T>& childnodes, std::vector<T>& childleafs, std::vector<T>& otherchildleafs, int n) {
  int64_t leafs_cnt = 0;
  int64_t nodes_cnt = childnodes.size();
  for (auto& childleaf : childleafs) {
    if (childleaf) {
      leafs_cnt++;
    }
  }
  for (auto& childleaf : otherchildleafs) {
    if (childleaf) {
      leafs_cnt++;
    }
  }

  std::vector<T> copy = childnodes;
  childnodes.resize(copy.size() * n);
  T leafs_cst = 0;
  T nodes_cst = 0;
  for (int i = 0; i < n; ++i) {
    for (size_t j = 0; j < copy.size(); ++j) {
      T curr_inc = childleafs[j] ? leafs_cst : nodes_cst;
      childnodes[j + i * copy.size()] = copy[j] + curr_inc;
    }

    leafs_cst += leafs_cnt;
    nodes_cst += nodes_cnt;
  }
}

template <typename T>
void MultiplyArraysValues(std::vector<T>& data, int64_t val) {
  for (auto& curr : data) {
    curr *= val;
  }
}

static void RunInvalidLeafTargetIdsTest(int64_t aggregate_function,
                                        int64_t n_targets,
                                        std::vector<int64_t> leaf_targetids,
                                        const std::string& expected_error) {
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);

  const int64_t post_transform = 0;
  std::vector<int64_t> tree_roots = {0};
  std::vector<uint8_t> nodes_modes = {0};
  std::vector<int64_t> nodes_featureids = {0};
  std::vector<double> nodes_splits = {0.0};
  std::vector<int64_t> nodes_truenodeids = {0};
  std::vector<int64_t> nodes_trueleafs = {1};
  std::vector<int64_t> nodes_falsenodeids = {0};
  std::vector<int64_t> nodes_falseleafs = {1};
  std::vector<double> leaf_weights = {1.0};

  auto nodes_modes_as_tensor = make_tensor(nodes_modes, "nodes_modes");
  auto nodes_splits_as_tensor = make_tensor(nodes_splits, "nodes_splits");
  auto leaf_weights_as_tensor = make_tensor(leaf_weights, "leaf_weight");

  test.AddAttribute("n_targets", n_targets);
  test.AddAttribute("aggregate_function", aggregate_function);
  test.AddAttribute("post_transform", post_transform);
  test.AddAttribute("tree_roots", tree_roots);
  test.AddAttribute("nodes_modes", nodes_modes_as_tensor);
  test.AddAttribute("nodes_featureids", nodes_featureids);
  test.AddAttribute("nodes_splits", nodes_splits_as_tensor);
  test.AddAttribute("nodes_truenodeids", nodes_truenodeids);
  test.AddAttribute("nodes_trueleafs", nodes_trueleafs);
  test.AddAttribute("nodes_falsenodeids", nodes_falsenodeids);
  test.AddAttribute("nodes_falseleafs", nodes_falseleafs);
  test.AddAttribute("leaf_targetids", leaf_targetids);
  test.AddAttribute("leaf_weights", leaf_weights_as_tensor);

  const int64_t output_targets = n_targets > 0 ? n_targets : 0;
  test.AddInput<double>("X", {1, 1}, {1.0});
  test.AddOutput<double>("Y", {1, output_targets}, std::vector<double>(static_cast<size_t>(output_targets), 0.0));
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error);
}

static void RunInvalidTreeStructureTest(int64_t tree_root,
                                        int64_t true_node_id,
                                        int64_t true_leaf,
                                        const std::string& expected_error,
                                        uint8_t node_mode = 0) {
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);

  auto nodes_modes = make_tensor(std::vector<uint8_t>{node_mode}, "nodes_modes");
  auto nodes_splits = make_tensor(std::vector<float>{0.0f}, "nodes_splits");
  auto leaf_weights = make_tensor(std::vector<float>{1.0f}, "leaf_weights");

  test.AddAttribute("n_targets", static_cast<int64_t>(1));
  test.AddAttribute("aggregate_function", static_cast<int64_t>(1));
  test.AddAttribute("post_transform", static_cast<int64_t>(0));
  test.AddAttribute("tree_roots", std::vector<int64_t>{tree_root});
  test.AddAttribute("nodes_modes", nodes_modes);
  test.AddAttribute("nodes_featureids", std::vector<int64_t>{0});
  test.AddAttribute("nodes_splits", nodes_splits);
  test.AddAttribute("nodes_truenodeids", std::vector<int64_t>{true_node_id});
  test.AddAttribute("nodes_trueleafs", std::vector<int64_t>{true_leaf});
  test.AddAttribute("nodes_falsenodeids", std::vector<int64_t>{0});
  test.AddAttribute("nodes_falseleafs", std::vector<int64_t>{1});
  test.AddAttribute("leaf_targetids", std::vector<int64_t>{0});
  test.AddAttribute("leaf_weights", leaf_weights);

  test.AddInput<float>("X", {1, 1}, {0.0f});
  test.AddOutput<float>("Y", {1, 1}, {0.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error);
}

template <typename T>
void GenTreeAndRunTest(const std::vector<T>& X, const std::vector<T>& Y, const int64_t& aggregate_function, int n_trees = 1) {
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);
  int64_t n_targets = 2;

  int64_t post_transform = 0;
  std::vector<int64_t> tree_roots = {0};
  std::vector<int64_t> nodes_featureids = {0, 0, 0};
  std::vector<uint8_t> nodes_modes = {0, 0, 0};
  std::vector<T> nodes_splits = {3.14f, 1.2f, 4.2f};
  std::vector<int64_t> nodes_truenodeids = {1, 0, 1};
  std::vector<int64_t> nodes_trueleafs = {0, 1, 1};
  std::vector<int64_t> nodes_falsenodeids = {2, 2, 3};
  std::vector<int64_t> nodes_falseleafs = {0, 1, 1};

  std::vector<int64_t> leaf_targetids = {0, 1, 0, 1};
  std::vector<T> leaf_weights = {5.23f, 12.12f, -12.23f, 7.21f};

  if (n_trees > 1) {
    // Multiplies the number of trees to test the parallelization by trees.
    MultiplyUpdateArray(tree_roots, n_trees, (int64_t)nodes_truenodeids.size());
    MultiplyUpdateArray(nodes_featureids, n_trees);
    MultiplyUpdateChildnode(nodes_truenodeids, nodes_trueleafs, nodes_falseleafs, n_trees);
    MultiplyUpdateChildnode(nodes_falsenodeids, nodes_falseleafs, nodes_trueleafs, n_trees);
    MultiplyUpdateArray(nodes_trueleafs, n_trees);
    MultiplyUpdateArray(nodes_falseleafs, n_trees);
    MultiplyUpdateArray(leaf_targetids, n_trees);
    MultiplyUpdateArray(nodes_modes, n_trees);
    MultiplyUpdateArray(nodes_splits, n_trees);
    MultiplyUpdateArray(leaf_weights, n_trees);
  }

  auto nodes_modes_as_tensor = make_tensor(nodes_modes, "nodes_modes");
  auto nodes_splits_as_tensor = make_tensor(nodes_splits, "nodes_splits");
  auto leaf_weights_as_tensor = make_tensor(leaf_weights, "leaf_weight");

  // add attributes
  test.AddAttribute("n_targets", n_targets);
  test.AddAttribute("aggregate_function", aggregate_function);
  test.AddAttribute("post_transform", post_transform);
  test.AddAttribute("tree_roots", tree_roots);
  test.AddAttribute("nodes_modes", nodes_modes_as_tensor);
  test.AddAttribute("nodes_featureids", nodes_featureids);
  test.AddAttribute("nodes_splits", nodes_splits_as_tensor);
  test.AddAttribute("nodes_truenodeids", nodes_truenodeids);
  test.AddAttribute("nodes_trueleafs", nodes_trueleafs);
  test.AddAttribute("nodes_falsenodeids", nodes_falsenodeids);
  test.AddAttribute("nodes_falseleafs", nodes_falseleafs);
  test.AddAttribute("leaf_targetids", leaf_targetids);
  test.AddAttribute("leaf_weights", leaf_weights_as_tensor);

  // fill input data
  test.AddInput<T>("X", {3, 2}, X);
  test.AddOutput<T>("Y", {3, 2}, Y);
  test.Run();
}

template <typename T>
void GenTreeAndRunTestWithSetMembership(const std::vector<T>& X, const std::vector<T>& Y, const int64_t& aggregate_function, int n_trees = 1) {
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);
  int64_t n_targets = 4;

  int64_t post_transform = 0;
  std::vector<int64_t> tree_roots = {0};
  std::vector<int64_t> nodes_featureids = {0, 0, 0};
  std::vector<int64_t> nodes_truenodeids = {1, 0, 1};
  std::vector<int64_t> nodes_trueleafs = {0, 1, 1};
  std::vector<int64_t> nodes_falsenodeids = {2, 2, 3};
  std::vector<int64_t> nodes_falseleafs = {1, 0, 1};
  std::vector<int64_t> leaf_targetids = {0, 1, 2, 3};

  std::vector<uint8_t> nodes_modes = {0, 6, 6};
  std::vector<T> nodes_splits = {11.f, 232344.f, NAN};
  std::vector<T> membership_values = {1.2f, 3.7f, 8.f, 9.f, NAN, 12.f, 7.f, NAN};
  std::vector<T> leaf_weights = {1.f, 10.f, 1000.f, 100.f};

  if (n_trees > 1) {
    // Multiplies the number of trees to test the parallelization by trees.
    MultiplyUpdateArray(tree_roots, n_trees, (int64_t)nodes_truenodeids.size());
    MultiplyUpdateArray(nodes_featureids, n_trees);
    MultiplyUpdateChildnode(nodes_truenodeids, nodes_trueleafs, nodes_falseleafs, n_trees);
    MultiplyUpdateChildnode(nodes_falsenodeids, nodes_falseleafs, nodes_trueleafs, n_trees);
    MultiplyUpdateArray(nodes_trueleafs, n_trees);
    MultiplyUpdateArray(nodes_falseleafs, n_trees);
    MultiplyUpdateArray(leaf_targetids, n_trees);
    MultiplyUpdateArray(nodes_modes, n_trees);
    MultiplyUpdateArray(nodes_splits, n_trees);
    MultiplyUpdateArray(membership_values, n_trees);
    MultiplyUpdateArray(leaf_weights, n_trees);
  }

  auto nodes_modes_as_tensor = make_tensor(nodes_modes, "nodes_modes");
  auto nodes_splits_as_tensor = make_tensor(nodes_splits, "nodes_splits");
  auto membership_values_as_tensor = make_tensor(membership_values, "membership_values");
  auto leaf_weights_as_tensor = make_tensor(leaf_weights, "leaf_weight");

  // add attributes
  test.AddAttribute("n_targets", n_targets);
  test.AddAttribute("aggregate_function", aggregate_function);
  test.AddAttribute("post_transform", post_transform);
  test.AddAttribute("tree_roots", tree_roots);
  test.AddAttribute("nodes_modes", nodes_modes_as_tensor);
  test.AddAttribute("nodes_featureids", nodes_featureids);
  test.AddAttribute("nodes_splits", nodes_splits_as_tensor);
  test.AddAttribute("membership_values", membership_values_as_tensor);
  test.AddAttribute("nodes_truenodeids", nodes_truenodeids);
  test.AddAttribute("nodes_trueleafs", nodes_trueleafs);
  test.AddAttribute("nodes_falsenodeids", nodes_falsenodeids);
  test.AddAttribute("nodes_falseleafs", nodes_falseleafs);
  test.AddAttribute("leaf_targetids", leaf_targetids);
  test.AddAttribute("leaf_weights", leaf_weights_as_tensor);

  // fill input data
  test.AddInput<T>("X", {6, 1}, X);
  test.AddOutput<T>("Y", {6, 4}, Y);
  test.Run();
}

TEST(MLOpTest, TreeEnsembleFloat) {
  std::vector<float> X = {1.2f, 3.4f, -0.12f, 1.66f, 4.14f, 1.77f};
  std::vector<float> Y = {5.23f, 0.f, 5.23f, 0.f, 0.f, 12.12f};
  GenTreeAndRunTest<float>(X, Y, 1, 1);

  Y = {15.69f, 0.f, 15.69f, 0.f, 0.f, 36.36f};
  GenTreeAndRunTest<float>(X, Y, 1, 3);
}

TEST(MLOpTest, TreeEnsembleDouble) {
  std::vector<double> X = {1.2f, 3.4f, -0.12f, 1.66f, 4.14f, 1.77f};
  std::vector<double> Y = {5.23f, 0.f, 5.23f, 0.f, 0.f, 12.12f};
  GenTreeAndRunTest<double>(X, Y, 1, 1);

  MultiplyArraysValues(Y, 3);
  GenTreeAndRunTest<double>(X, Y, 1, 3);
}

TEST(MLOpTest, TreeEnsembleSetMembership) {
  std::vector<double> X = {1.2f, 3.4f, -0.12f, NAN, 12.0f, 7.0f};
  std::vector<double> Y = {
      1.f, 0.f, 0.f, 0.f,
      0.f, 0.f, 0.f, 100.f,
      0.f, 0.f, 0.f, 100.f,
      0.f, 0.f, 1000.f, 0.f,
      0.f, 0.f, 1000.f, 0.f,
      0.f, 10.f, 0.f, 0.f};
  GenTreeAndRunTestWithSetMembership<double>(X, Y, 1, 1);

  MultiplyArraysValues(Y, 5);
  GenTreeAndRunTestWithSetMembership<double>(X, Y, 1, 5);
}

TEST(MLOpTest, TreeEnsembleLeafOnly) {
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);
  int64_t n_targets = 1;

  int64_t aggregate_function = 1;
  int64_t post_transform = 0;
  std::vector<int64_t> tree_roots = {0, 2};
  std::vector<uint8_t> nodes_modes = {0, 0, 0};
  std::vector<int64_t> nodes_featureids = {0, 0, 0};
  std::vector<double> nodes_splits = {0.f, 0.f, 0.f};
  std::vector<int64_t> nodes_truenodeids = {0, 0, 1};
  std::vector<int64_t> nodes_trueleafs = {1, 1, 1};
  std::vector<int64_t> nodes_falsenodeids = {0, 0, 1};
  std::vector<int64_t> nodes_falseleafs = {1, 1, 1};

  std::vector<int64_t> leaf_targetids = {0, 0};
  std::vector<double> leaf_weights = {6.23f, 1.77f};

  auto nodes_modes_as_tensor = make_tensor(nodes_modes, "nodes_modes");
  auto nodes_splits_as_tensor = make_tensor(nodes_splits, "nodes_splits");
  auto leaf_weights_as_tensor = make_tensor(leaf_weights, "leaf_weight");

  // add attributes
  test.AddAttribute("n_targets", n_targets);
  test.AddAttribute("aggregate_function", aggregate_function);
  test.AddAttribute("post_transform", post_transform);
  test.AddAttribute("tree_roots", tree_roots);
  test.AddAttribute("nodes_modes", nodes_modes_as_tensor);
  test.AddAttribute("nodes_featureids", nodes_featureids);
  test.AddAttribute("nodes_splits", nodes_splits_as_tensor);
  test.AddAttribute("nodes_truenodeids", nodes_truenodeids);
  test.AddAttribute("nodes_trueleafs", nodes_trueleafs);
  test.AddAttribute("nodes_falsenodeids", nodes_falsenodeids);
  test.AddAttribute("nodes_falseleafs", nodes_falseleafs);
  test.AddAttribute("leaf_targetids", leaf_targetids);
  test.AddAttribute("leaf_weights", leaf_weights_as_tensor);

  // fill input data
  std::vector<double> X = {1.f, 4.f};
  std::vector<double> Y = {8.0f, 8.0f};

  test.AddInput<double>("X", {2, 1}, X);
  test.AddOutput<double>("Y", {2, 1}, Y);
  test.Run();
}

TEST(MLOpTest, TreeEnsembleMinLeafTargetIdsOutsideBoundary) {
  RunInvalidLeafTargetIdsTest(
      2,
      2,
      {5},
      "At least one value (5) in target/class ids is greater or equal to the target/class count (2)");
}

TEST(MLOpTest, TreeEnsembleMaxLeafTargetIdsOutsideBoundary) {
  RunInvalidLeafTargetIdsTest(
      3,
      2,
      {5},
      "At least one value (5) in target/class ids is greater or equal to the target/class count (2)");
}

TEST(MLOpTest, TreeEnsembleNegativeLeafTargetIds) {
  RunInvalidLeafTargetIdsTest(
      1,
      2,
      {-1},
      "target/class ids cannot have negative values (-1)");
}

TEST(MLOpTest, TreeEnsembleRejectsOutOfRangeRoot) {
  RunInvalidTreeStructureTest(1, 0, 1, "tree_roots contains out-of-range node index 1");
}

TEST(MLOpTest, TreeEnsembleRejectsOutOfRangeChild) {
  RunInvalidTreeStructureTest(0, 1, 0, "references out-of-range node index 1");
}

TEST(MLOpTest, TreeEnsembleRejectsCycle) {
  RunInvalidTreeStructureTest(0, 0, 0, "contains a cycle or shared internal node at index 0");
}

TEST(MLOpTest, TreeEnsembleRejectsEmptyMembershipValues) {
  RunInvalidTreeStructureTest(0, 1, 1, "must have at least one membership value", 6);
  RunInvalidTreeStructureTest(0, 1, 1, "must have at least one membership value", 8);
}

TEST(MLOpTest, TreeEnsembleZeroTargets) {
  RunInvalidLeafTargetIdsTest(
      1,
      0,
      {0},
      "target/class count must be positive, got 0");
}

TEST(MLOpTest, TreeEnsembleLeafLike) {
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);
  int64_t n_targets = 1;

  int64_t aggregate_function = 1;  // SUM
  int64_t post_transform = 0;      // NONE
  std::vector<int64_t> tree_roots = {0, 2};
  std::vector<uint8_t> nodes_modes = {0, 0, 0, 0, 0};  // BRANCH_LEQ
  std::vector<int64_t> nodes_featureids = {0, 1, 0, 1, 2};
  std::vector<double> nodes_splits = {2.0, 2.0, 3.0, 2.0, 1.0};
  std::vector<int64_t> nodes_truenodeids = {1, 0, 3, 4, 5};
  std::vector<int64_t> nodes_trueleafs = {0, 1, 1, 1, 1};
  std::vector<int64_t> nodes_falsenodeids = {2, 1, 3, 4, 6};
  std::vector<int64_t> nodes_falseleafs = {1, 1, 0, 0, 1};

  std::vector<int64_t> leaf_targetids = {0, 0, 0, 0, 0, 0, 0};
  std::vector<double> leaf_weights = {100.0, 0.0, 25.0, 0.5, -0.5, -5.0, -9.0};

  auto nodes_modes_as_tensor = make_tensor(nodes_modes, "nodes_modes");
  auto nodes_splits_as_tensor = make_tensor(nodes_splits, "nodes_splits");
  auto leaf_weights_as_tensor = make_tensor(leaf_weights, "leaf_weight");

  // add attributes
  test.AddAttribute("n_targets", n_targets);
  test.AddAttribute("aggregate_function", aggregate_function);
  test.AddAttribute("post_transform", post_transform);
  test.AddAttribute("tree_roots", tree_roots);
  test.AddAttribute("nodes_modes", nodes_modes_as_tensor);
  test.AddAttribute("nodes_featureids", nodes_featureids);
  test.AddAttribute("nodes_splits", nodes_splits_as_tensor);
  test.AddAttribute("nodes_truenodeids", nodes_truenodeids);
  test.AddAttribute("nodes_trueleafs", nodes_trueleafs);
  test.AddAttribute("nodes_falsenodeids", nodes_falsenodeids);
  test.AddAttribute("nodes_falseleafs", nodes_falseleafs);
  test.AddAttribute("leaf_targetids", leaf_targetids);
  test.AddAttribute("leaf_weights", leaf_weights_as_tensor);

  // fill input data
  std::vector<double> X = {7.0, 7.0, 4.0};
  std::vector<double> Y = {16.0};

  test.AddInput<double>("X", {1, 3}, X);
  test.AddOutput<double>("Y", {1, 1}, Y);
  test.Run();
}

TEST(MLOpTest, TreeEnsembleBigSet) {
  // https://github.com/microsoft/onnxruntime/issues/25400
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);
  int64_t n_targets = 1;

  int64_t aggregate_function = 1;
  int64_t post_transform = 0;
  std::vector<int64_t> tree_roots = {0};
  std::vector<uint8_t> nodes_modes = {6, 6, 6};
  std::vector<int64_t> nodes_featureids = {0, 0, 0};
  std::vector<float> nodes_splits = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
  std::vector<int64_t> nodes_truenodeids = {1, 0, 1};
  std::vector<int64_t> nodes_trueleafs = {0, 1, 1};
  std::vector<int64_t> nodes_falsenodeids = {2, 2, 3};
  std::vector<int64_t> nodes_falseleafs = {1, 0, 1};

  std::vector<int64_t> leaf_targetids = {0, 0, 0, 0};
  std::vector<float> leaf_weights = {1.f, 10.f, 100.f, 1000.f};
  std::vector<float> member_ship_values(106);
  for (size_t i = 0; i < member_ship_values.size(); i++) {
    member_ship_values[i] = static_cast<float>(i + 40);
  }
  member_ship_values[100] = std::numeric_limits<float>::quiet_NaN();
  member_ship_values[101] = 201;
  member_ship_values[102] = 202;
  member_ship_values[103] = std::numeric_limits<float>::quiet_NaN();
  member_ship_values[104] = 1000;
  member_ship_values[105] = std::numeric_limits<float>::quiet_NaN();

  auto nodes_modes_as_tensor = make_tensor(nodes_modes, "nodes_modes");
  auto nodes_splits_as_tensor = make_tensor(nodes_splits, "nodes_splits");
  auto leaf_weights_as_tensor = make_tensor(leaf_weights, "leaf_weight");
  auto member_ship_values_as_tensor = make_tensor(member_ship_values, "member_ship_values");

  // add attributes
  test.AddAttribute("n_targets", n_targets);
  test.AddAttribute("aggregate_function", aggregate_function);
  test.AddAttribute("post_transform", post_transform);
  test.AddAttribute("tree_roots", tree_roots);
  test.AddAttribute("nodes_modes", nodes_modes_as_tensor);
  test.AddAttribute("nodes_featureids", nodes_featureids);
  test.AddAttribute("nodes_splits", nodes_splits_as_tensor);
  test.AddAttribute("nodes_truenodeids", nodes_truenodeids);
  test.AddAttribute("nodes_trueleafs", nodes_trueleafs);
  test.AddAttribute("nodes_falsenodeids", nodes_falsenodeids);
  test.AddAttribute("nodes_falseleafs", nodes_falseleafs);
  test.AddAttribute("leaf_targetids", leaf_targetids);
  test.AddAttribute("leaf_weights", leaf_weights_as_tensor);
  test.AddAttribute("membership_values", member_ship_values_as_tensor);

  // fill input data
  std::vector<float> X = {98.f, 202.f, 1000.f};
  std::vector<float> Y = {1000.f, 100.f, 100.f};

  test.AddInput<float>("X", {3, 1}, X);
  test.AddOutput<float>("Y", {3, 1}, Y);
  test.Run();
}

TEST(MLOpTest, TreeEnsembleIssue25400) {
  // https://github.com/microsoft/onnxruntime/issues/25400
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);
  int64_t n_targets = 4;

  int64_t aggregate_function = 1;
  int64_t post_transform = 0;
  std::vector<int64_t> tree_roots = {0};
  std::vector<uint8_t> nodes_modes = {0, 6, 6};
  std::vector<int64_t> nodes_featureids = {0, 0, 0};
  std::vector<float> nodes_splits = {11.f, 232344.f, std::numeric_limits<float>::quiet_NaN()};
  std::vector<int64_t> nodes_truenodeids = {1, 0, 1};
  std::vector<int64_t> nodes_trueleafs = {0, 1, 1};
  std::vector<int64_t> nodes_falsenodeids = {2, 2, 3};
  std::vector<int64_t> nodes_falseleafs = {1, 0, 1};

  std::vector<int64_t> leaf_targetids = {0, 1, 2, 3};
  std::vector<float> leaf_weights = {1.f, 10.f, 1000.f, 100.f};
  std::vector<float> member_ship_values(40004);
  for (size_t i = 0; i < member_ship_values.size(); i++) {
    member_ship_values[i] = i % 4 == 0 ? 1.f : (i % 4 == 1 ? 3.f : (i % 4 == 2 ? 8.f : 9.f));
  }
  member_ship_values[40000] = std::numeric_limits<float>::quiet_NaN();
  member_ship_values[40001] = 12.f;
  member_ship_values[40002] = 7.f;
  member_ship_values[40003] = std::numeric_limits<float>::quiet_NaN();

  auto nodes_modes_as_tensor = make_tensor(nodes_modes, "nodes_modes");
  auto nodes_splits_as_tensor = make_tensor(nodes_splits, "nodes_splits");
  auto leaf_weights_as_tensor = make_tensor(leaf_weights, "leaf_weight");
  auto member_ship_values_as_tensor = make_tensor(member_ship_values, "member_ship_values");

  // add attributes
  test.AddAttribute("n_targets", n_targets);
  test.AddAttribute("aggregate_function", aggregate_function);
  test.AddAttribute("post_transform", post_transform);
  test.AddAttribute("tree_roots", tree_roots);
  test.AddAttribute("nodes_modes", nodes_modes_as_tensor);
  test.AddAttribute("nodes_featureids", nodes_featureids);
  test.AddAttribute("nodes_splits", nodes_splits_as_tensor);
  test.AddAttribute("nodes_truenodeids", nodes_truenodeids);
  test.AddAttribute("nodes_trueleafs", nodes_trueleafs);
  test.AddAttribute("nodes_falsenodeids", nodes_falsenodeids);
  test.AddAttribute("nodes_falseleafs", nodes_falseleafs);
  test.AddAttribute("leaf_targetids", leaf_targetids);
  test.AddAttribute("leaf_weights", leaf_weights_as_tensor);
  test.AddAttribute("membership_values", member_ship_values_as_tensor);

  // fill input data
  std::vector<float> X = {1.f, 4.f, 5.f, 6.f};
  std::vector<float> Y = {1.f, 0.f, 0.f, 0.f};

  test.AddInput<float>("X", {1, 4}, X);
  test.AddOutput<float>("Y", {1, 4}, Y);
  test.Run();
}

// In-memory external data references in node attributes are rejected by the ONNX checker
// during Graph::Resolve() (it validates that external data locations are regular files).
// In no-exceptions builds, the ONNX checker's fail_check calls abort() so these tests cannot run.
#if !defined(ORT_NO_EXCEPTIONS)

// In-memory external data references in node attributes are rejected during Graph::Resolve().
TEST(MLOpTest, TreeEnsembleRejectsInMemoryExternalDataInTensorAttribute) {
  OpTester test("TreeEnsemble", 5, onnxruntime::kMLDomain);

  // nodes_splits with in-memory external data reference (should be rejected)
  ONNX_NAMESPACE::TensorProto splits_proto;
  splits_proto.set_name("nodes_splits");
  splits_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  splits_proto.add_dims(1);
  splits_proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  auto* loc = splits_proto.add_external_data();
  loc->set_key("location");
  loc->set_value(ToUTF8String(onnxruntime::utils::kTensorProtoNativeEndianMemoryAddressTag));
  auto* offset = splits_proto.add_external_data();
  offset->set_key("offset");
  offset->set_value("12345678");
  auto* length = splits_proto.add_external_data();
  length->set_key("length");
  length->set_value("4");
  test.AddAttribute("nodes_splits", splits_proto);

  // Minimal valid structure for remaining attributes
  ONNX_NAMESPACE::TensorProto leaf_weights_proto;
  leaf_weights_proto.set_name("leaf_weights");
  leaf_weights_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  leaf_weights_proto.add_dims(2);
  leaf_weights_proto.add_float_data(1.0f);
  leaf_weights_proto.add_float_data(2.0f);
  test.AddAttribute("leaf_weights", leaf_weights_proto);

  ONNX_NAMESPACE::TensorProto modes_proto;
  modes_proto.set_name("nodes_modes");
  modes_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  modes_proto.add_dims(1);
  modes_proto.add_int32_data(0);
  test.AddAttribute("nodes_modes", modes_proto);

  test.AddAttribute("aggregate_function", static_cast<int64_t>(1));
  test.AddAttribute("leaf_targetids", std::vector<int64_t>{0, 0});
  test.AddAttribute("n_targets", static_cast<int64_t>(1));
  test.AddAttribute("nodes_falseleafs", std::vector<int64_t>{1});
  test.AddAttribute("nodes_falsenodeids", std::vector<int64_t>{1});
  test.AddAttribute("nodes_featureids", std::vector<int64_t>{0});
  test.AddAttribute("nodes_trueleafs", std::vector<int64_t>{1});
  test.AddAttribute("nodes_truenodeids", std::vector<int64_t>{0});
  test.AddAttribute("post_transform", static_cast<int64_t>(0));
  test.AddAttribute("tree_roots", std::vector<int64_t>{0});

  std::vector<float> X = {1.f};
  test.AddInput<float>("X", {1, 1}, X);
  test.AddOutput<float>("Y", {1, 1}, {0.f});

  // Error originates from the ONNX checker (checker::check_node) during Graph::Resolve().
  // There is no way to disable this check.
  test.Run(OpTester::ExpectResult::kExpectFailure, "is not regular file");
}

#endif  // !defined(ORT_NO_EXCEPTIONS)

// 32-bit libstdc++ still cuts the node id off, so only MSVC is checked.
#ifdef _MSC_VER
TEST(MLOpTest, TreeNodeElementIdHashSpreadsNodesOfOneTree) {
  using ml::detail::TreeNodeElementId;
  constexpr int64_t num_nodes = 10000;
  std::unordered_set<TreeNodeElementId, TreeNodeElementId::hash_fn> ids;
  ids.reserve(num_nodes);
  for (int64_t i = 0; i < num_nodes; ++i) {
    ids.insert(TreeNodeElementId{0, i});
  }

  size_t largest_bucket = 0;
  for (size_t b = 0; b < ids.bucket_count(); ++b) {
    largest_bucket = std::max(largest_bucket, ids.bucket_size(b));
  }
  EXPECT_LT(largest_bucket, size_t{100});
}
#endif

}  // namespace test
}  // namespace onnxruntime
