// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "core/framework/to_tensor_proto_element_type.h"
#include "core/graph/model.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "gtest/gtest.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime::test {
namespace {

template <typename T>
float RoundTo(float value) {
  if constexpr (std::is_same_v<T, MLFloat16>) {
    return MLFloat16(value).ToFloat();
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    return BFloat16(value).ToFloat();
  } else {
    return value;
  }
}

template <typename T>
std::vector<T> ToTensorType(const std::vector<float>& data) {
  if constexpr (std::is_same_v<T, MLFloat16>) {
    return ToFloat16(data);
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    return ToBFloat16(data);
  } else {
    return data;
  }
}

std::vector<float> RandomValues(size_t count, float low, float high, std::mt19937& gen) {
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> values(count);
  for (float& v : values) {
    v = dist(gen);
  }
  return values;
}

struct SandwichNormCase {
  int rows;
  int hidden;
  bool with_update;
  bool with_residual_out;
  bool constant_scales;  // initializer scales take the programmatic-dependent-launch path
};

struct SandwichNormData {
  std::vector<float> residual, update, scale, post_scale, y, r;
};

constexpr float kEpsilon = 1e-5f;
constexpr float kPostEpsilon = 1e-6f;

// The reference of the schema: float arithmetic, rounding to T after the normalized update, after the residual add
// and for Y.
template <typename T>
SandwichNormData MakeSandwichNormData(const SandwichNormCase& c) {
  std::mt19937 gen(static_cast<uint32_t>(c.rows * 131 + c.hidden));
  const size_t count = static_cast<size_t>(c.rows) * c.hidden;
  SandwichNormData data;
  auto& [residual, update, scale, post_scale, y, r] = data;
  residual = RandomValues(count, -4.f, 4.f, gen);
  update = RandomValues(count, -60.f, 60.f, gen);
  for (float& v : residual) v = RoundTo<T>(v);
  for (float& v : update) v = RoundTo<T>(v);
  scale = RandomValues(c.hidden, 0.5f, 1.5f, gen);
  post_scale = RandomValues(c.hidden, 0.05f, 0.3f, gen);

  r.resize(count);
  y.resize(count);
  for (int row = 0; row < c.rows; ++row) {
    const size_t base = static_cast<size_t>(row) * c.hidden;
    if (c.with_update) {
      double sum = 0.0;
      for (int i = 0; i < c.hidden; ++i) sum += static_cast<double>(update[base + i]) * update[base + i];
      const float inv = 1.f / std::sqrt(static_cast<float>(sum / c.hidden) + kPostEpsilon);
      for (int i = 0; i < c.hidden; ++i) {
        r[base + i] = RoundTo<T>(residual[base + i] + RoundTo<T>(update[base + i] * inv * post_scale[i]));
      }
    } else {
      for (int i = 0; i < c.hidden; ++i) r[base + i] = residual[base + i];
    }
    double sum = 0.0;
    for (int i = 0; i < c.hidden; ++i) sum += static_cast<double>(r[base + i]) * r[base + i];
    const float inv = 1.f / std::sqrt(static_cast<float>(sum / c.hidden) + kEpsilon);
    for (int i = 0; i < c.hidden; ++i) y[base + i] = RoundTo<T>(r[base + i] * inv * scale[i]);
  }
  return data;
}

template <typename T>
void RunSandwichNormCase(const SandwichNormCase& c, float tolerance) {
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  if (auto cuda = DefaultCudaExecutionProvider()) {
    providers.push_back(std::move(cuda));
  }
  if (providers.empty()) {
    GTEST_SKIP() << "SandwichNorm is implemented for CUDA only";
  }

  const SandwichNormData data = MakeSandwichNormData<T>(c);
  const std::vector<int64_t> dims = {c.rows, c.hidden};
  OpTester test("SandwichNorm", 1, onnxruntime::kMSDomain);
  test.AddAttribute<float>("epsilon", kEpsilon);
  test.AddAttribute<float>("post_epsilon", kPostEpsilon);
  test.AddInput<T>("residual", dims, ToTensorType<T>(data.residual));
  if (c.with_update) {
    test.AddInput<T>("update", dims, ToTensorType<T>(data.update));
  } else {
    test.AddOptionalInputEdge<T>();
  }
  test.AddInput<float>("scale", {c.hidden}, data.scale, c.constant_scales);
  if (c.with_update) {
    test.AddInput<float>("post_scale", {c.hidden}, data.post_scale, c.constant_scales);
  } else {
    test.AddOptionalInputEdge<float>();
  }
  test.AddOutput<T>("Y", dims, ToTensorType<T>(data.y));
  if (c.with_residual_out) {
    test.AddOutput<T>("residual_out", dims, ToTensorType<T>(data.r));
  }
  test.SetOutputTolerance(tolerance, tolerance);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}

// Runs the case with every tensor bound one element into its allocation, so that no 16-byte access is aligned.
template <typename T>
void RunSandwichNormCaseAtElementOffset(const SandwichNormCase& c, float tolerance) {
  auto ep = DefaultCudaExecutionProvider();
  if (ep == nullptr) {
    GTEST_SKIP() << "SandwichNorm is implemented for CUDA only";
  }
  const SandwichNormData data = MakeSandwichNormData<T>(c);

  Model model("sandwich_norm_offset_buffers", true, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 17}, {kMSDomain, 1}}, {}, DefaultLoggingManager().DefaultLogger(),
              ModelOptions(true, true));
  auto& graph = model.MainGraph();
  const auto arg = [&graph](const char* name, int32_t element_type) {
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(element_type);
    return &graph.GetOrCreateNodeArg(name, &type);
  };
  const auto t_type = utils::ToTensorProtoElementType<T>();
  const auto float_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
  auto& node = graph.AddNode("sandwich_norm", "SandwichNorm", "",
                             {arg("residual", t_type), arg("update", t_type), arg("scale", float_type),
                              arg("post_scale", float_type)},
                             {arg("Y", t_type), arg("residual_out", t_type)}, nullptr, kMSDomain);
  node.AddAttribute("epsilon", kEpsilon);
  node.AddAttribute("post_epsilon", kPostEpsilon);
  ASSERT_STATUS_OK(graph.Resolve());
  std::stringstream model_stream;
  ASSERT_TRUE(model.ToProto().SerializeToOstream(&model_stream));

  InferenceSession session(SessionOptions{}, GetEnvironment());
  IExecutionProvider* ep_ptr = ep.get();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
  ASSERT_STATUS_OK(session.Load(model_stream));
  ASSERT_STATUS_OK(session.Initialize());
  const auto allocators = ep_ptr->CreatePreferredAllocators();
  const auto device_info = std::find_if(allocators.begin(), allocators.end(), [](const auto& allocator) {
    return allocator->Info().device.Type() == OrtDevice::GPU && allocator->Info().mem_type == OrtMemTypeDefault &&
           allocator->Info().alloc_type != OrtAllocatorType::OrtReadOnlyAllocator;
  });
  ASSERT_NE(device_info, allocators.end());
  const AllocatorPtr device_allocator = session.GetAllocator((*device_info)->Info());
  const AllocatorPtr cpu_allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];

  std::vector<IAllocatorUniquePtr<uint8_t>> allocations;
  const auto offset_value = [&](MLDataType type, const TensorShape& shape) {
    const size_t element_bytes = type->AsPrimitiveDataType()->Size();
    const size_t bytes = (static_cast<size_t>(shape.Size()) + 1) * element_bytes;
    allocations.push_back(IAllocator::MakeUniquePtr<uint8_t>(device_allocator, bytes));
    OrtValue value;
    Tensor::InitOrtValue(type, shape, allocations.back().get() + element_bytes, device_allocator->Info(), value);
    return value;
  };
  const TensorShape shape{c.rows, c.hidden};
  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  const auto bind_input = [&](const char* name, const auto& values, const TensorShape& input_shape) {
    using Element = typename std::decay_t<decltype(values)>::value_type;
    OrtValue value = offset_value(DataTypeImpl::GetType<Element>(), input_shape);
    const Tensor host(DataTypeImpl::GetType<Element>(), input_shape, const_cast<Element*>(values.data()),
                      cpu_allocator->Info());
    ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(host, *value.GetMutable<Tensor>()));
    ASSERT_STATUS_OK(binding->BindInput(name, value));
  };
  bind_input("residual", ToTensorType<T>(data.residual), shape);
  bind_input("update", ToTensorType<T>(data.update), shape);
  bind_input("scale", data.scale, TensorShape{c.hidden});
  bind_input("post_scale", data.post_scale, TensorShape{c.hidden});
  ASSERT_STATUS_OK(binding->BindOutput("Y", offset_value(DataTypeImpl::GetType<T>(), shape)));
  ASSERT_STATUS_OK(binding->BindOutput("residual_out", offset_value(DataTypeImpl::GetType<T>(), shape)));
  ASSERT_STATUS_OK(session.Run(RunOptions{}, *binding));
  ASSERT_STATUS_OK(binding->SynchronizeOutputs());

  const std::vector<float>* expected[] = {&data.y, &data.r};
  for (size_t output = 0; output < 2; ++output) {
    Tensor host(DataTypeImpl::GetType<T>(), shape, cpu_allocator);
    ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(binding->GetOutputs()[output].template Get<Tensor>(), host));
    const auto actual = host.DataAsSpan<T>();
    for (size_t i = 0; i < actual.size(); ++i) {
      const float want = (*expected[output])[i];
      const float got = static_cast<float>(actual[i]);
      ASSERT_NEAR(got, want, tolerance * (1.f + std::abs(want))) << "output " << output << ", element " << i;
    }
  }
}

}  // namespace

// Hidden sizes cover the 16-byte vectorized kernel (H a multiple of 16 bytes) and the scalar one, the 256- and
// 1024-thread blocks and one to eight values per thread; Muse Glimmer uses H = 6656. 1024 rows and more take the
// streaming kernel. Rows of more than 8192 vectors or, on the scalar path, elements take the kernel for any width.
TEST(SandwichNormTest, BFloat16) {
  for (const SandwichNormCase& c : {SandwichNormCase{4, 6656, true, true, true},
                                    SandwichNormCase{3, 6656, false, false, true},
                                    SandwichNormCase{2, 6656, true, false, false},
                                    SandwichNormCase{5, 1001, true, true, true},
                                    SandwichNormCase{2, 20000, true, true, true},
                                    SandwichNormCase{1, 64, true, true, false},
                                    SandwichNormCase{1030, 6656, true, true, true},
                                    SandwichNormCase{1024, 6656, false, true, false},
                                    SandwichNormCase{1100, 1001, true, true, true},
                                    SandwichNormCase{1024, 20000, true, false, true},
                                    SandwichNormCase{2, 8192, true, true, true},
                                    SandwichNormCase{3, 8193, true, true, true},
                                    SandwichNormCase{2, 8193, false, false, false},
                                    SandwichNormCase{1024, 8193, true, true, true},
                                    SandwichNormCase{2, 70000, true, true, true}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " hidden=" << c.hidden << " update=" << c.with_update
                                    << " residual_out=" << c.with_residual_out << " constant=" << c.constant_scales);
    RunSandwichNormCase<BFloat16>(c, 1.6e-2f);
  }
}

TEST(SandwichNormTest, Float16) {
  for (const SandwichNormCase& c : {SandwichNormCase{4, 2048, true, true, true},
                                    SandwichNormCase{3, 1001, true, true, false},
                                    SandwichNormCase{2, 512, false, true, true}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " hidden=" << c.hidden << " update=" << c.with_update);
    RunSandwichNormCase<MLFloat16>(c, 2e-3f);
  }
}

TEST(SandwichNormTest, Float) {
  for (const SandwichNormCase& c : {SandwichNormCase{3, 7, true, true, false},
                                    SandwichNormCase{2, 4096, true, true, true},
                                    SandwichNormCase{2, 33, false, false, true},
                                    SandwichNormCase{2, 8193, true, true, true}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " hidden=" << c.hidden << " update=" << c.with_update);
    RunSandwichNormCase<float>(c, 1e-5f);
  }
}

// H = 20000 fits the vectorized kernel, but tensors bound at an element offset take the scalar path, where it does not.
TEST(SandwichNormTest, WideRowsAtElementOffset) {
  RunSandwichNormCaseAtElementOffset<BFloat16>(SandwichNormCase{3, 20000, true, true, false}, 1.6e-2f);
  RunSandwichNormCaseAtElementOffset<MLFloat16>(SandwichNormCase{3, 20000, true, true, false}, 2e-3f);
  RunSandwichNormCaseAtElementOffset<BFloat16>(SandwichNormCase{2, 6656, true, true, false}, 1.6e-2f);
}

TEST(SandwichNormTest, UpdateRequiresPostScale) {
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  if (auto cuda = DefaultCudaExecutionProvider()) {
    providers.push_back(std::move(cuda));
  }
  if (providers.empty()) {
    GTEST_SKIP() << "SandwichNorm is implemented for CUDA only";
  }
  OpTester test("SandwichNorm", 1, onnxruntime::kMSDomain);
  test.AddInput<float>("residual", {1, 4}, {1.f, 2.f, 3.f, 4.f});
  test.AddInput<float>("update", {1, 4}, {1.f, 1.f, 1.f, 1.f});
  test.AddInput<float>("scale", {4}, {1.f, 1.f, 1.f, 1.f});
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {1, 4}, {0.f, 0.f, 0.f, 0.f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "post_scale is required with update", {}, nullptr, &providers);
}

}  // namespace onnxruntime::test
