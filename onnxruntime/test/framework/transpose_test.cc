// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "core/framework/ort_value.h"
#include "core/framework/transpose_helper.h"

namespace onnxruntime {
namespace test {

TEST(TransposeIsMovingSingleAxis, test1) {
  std::array<size_t, 4> perm{1, 2, 3, 0};
  size_t from = 0, to = 0;
  ASSERT_TRUE(IsTransposeMovingSingleAxis(perm, from, to));
  ASSERT_EQ(from, static_cast<size_t>(0));
  ASSERT_EQ(to, static_cast<size_t>(3));
}

TEST(TransposeIsMovingSingleAxis, test2) {
  std::array<size_t, 4> perm{0, 2, 3, 1};
  size_t from = 0, to = 0;
  ASSERT_TRUE(IsTransposeMovingSingleAxis(perm, from, to));
  ASSERT_EQ(from, static_cast<size_t>(1));
  ASSERT_EQ(to, static_cast<size_t>(3));
}

TEST(TransposeIsMovingSingleAxis, test3) {
  std::array<size_t, 4> perm{3, 1, 0, 2};
  size_t from = 0, to = 0;
  ASSERT_FALSE(IsTransposeMovingSingleAxis(perm, from, to));
}

TEST(TransposeIsMovingSingleAxis, test4) {
  std::array<size_t, 4> perm{0, 1, 2, 3};
  size_t from = 0, to = 0;
  ASSERT_FALSE(IsTransposeMovingSingleAxis(perm, from, to));
}

TEST(SingleAxisTranspose, EmptyTensor) {
  const std::array<size_t, 4> perm{0, 2, 1, 3};
  auto allocator = std::make_shared<CPUAllocator>();
  for (size_t zero_dim = 0; zero_dim < perm.size(); ++zero_dim) {
    TensorShapeVector dims{2, 3, 4, 5};
    dims[zero_dim] = 0;
    const TensorShape shape{dims};
    std::swap(dims[1], dims[2]);
    OrtValue input;
    OrtValue reshaped_input;
    OrtValue output;
    Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), shape, allocator, input);
    Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{0}, allocator, reshaped_input);
    Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{dims}, allocator, output);
    SingleAxisTranspose(perm, input.Get<Tensor>(), *output.GetMutable<Tensor>(), 2, 1);
    SingleAxisTranspose(perm, reshaped_input.Get<Tensor>(), *output.GetMutable<Tensor>(), 1, 2, &shape);
  }
}
}  // namespace test
}  // namespace onnxruntime
