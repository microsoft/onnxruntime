// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test_util.h"

template <typename QuantInt>
class MlasDequantizeLinearTest : public MlasTestBase {
 private:
  MatrixGuardBuffer<QuantInt> BufferInput;
  MatrixGuardBuffer<float> BufferOutput;
  MatrixGuardBuffer<float> BufferOutputReference;

  void GenerateReference(const QuantInt* Input, float* OutputReference, size_t N, float Scale, QuantInt ZeroPoint) {
    int32_t ZeroPointS32 = static_cast<int32_t>(ZeroPoint);

    for (size_t n = 0; n < N; n++) {
      OutputReference[n] = static_cast<float>(static_cast<int32_t>(Input[n]) - ZeroPointS32) * Scale;
    }
  }

  void Test(size_t N) {
    QuantInt* Input = BufferInput.GetBuffer(N);
    float* Output = BufferOutput.GetBuffer(N);
    float* OutputReference = BufferOutputReference.GetBuffer(N);

    std::default_random_engine generator(static_cast<unsigned>(N));

    std::uniform_real_distribution<float> min_gen(-10.f, -10e-3f);
    float MinimumValue = min_gen(generator);

    std::uniform_real_distribution<float> max_gen(10e-3f, 10.f);
    float MaximumValue = max_gen(generator);

    float Scale = (MaximumValue - MinimumValue) / 512.f;

    std::uniform_int_distribution<int32_t> zp_distribution(std::numeric_limits<QuantInt>::min(),
                                                           std::numeric_limits<QuantInt>::max());
    QuantInt ZeroPoint = static_cast<QuantInt>(zp_distribution(generator));

    for (size_t n = 0; n < N; n++) {
      Input[n] = static_cast<QuantInt>(zp_distribution(generator));
    }

    GenerateReference(Input, OutputReference, N, Scale, ZeroPoint);
    MlasDequantizeLinear(Input, Output, N, Scale, ZeroPoint);

    for (size_t n = 0; n < N; n++) {
      ASSERT_EQ(Output[n], OutputReference[n]) << ", size=" << N << ", index=" << n;
    }
  }

 public:
  static const char* GetTestSuiteName() {
    if constexpr (std::is_same_v<QuantInt, int8_t>) {
      return "DequantizeLinearS8";
    } else if constexpr (std::is_same_v<QuantInt, uint8_t>) {
      return "DequantizeLinearU8";
    } else if constexpr (std::is_same_v<QuantInt, int16_t>) {
      return "DequantizeLinearS16";
    } else {
      return "DequantizeLinearU16";
    }
  }

  void ExecuteShort(void) override {
    for (size_t n = 1; n <= 512; n++) {
      Test(n);
    }
  }
};

template <bool IsSigned>
class MlasDequantizeLinear4BitTest : public MlasTestBase {
 private:
  MatrixGuardBuffer<uint8_t> BufferInput;
  MatrixGuardBuffer<float> BufferOutput;
  MatrixGuardBuffer<float> BufferOutputReference;

  void Test(size_t N) {
    const size_t packed_bytes = (N + 1) / 2;
    uint8_t* Input = BufferInput.GetBuffer(packed_bytes);
    float* Output = BufferOutput.GetBuffer(N);
    float* OutputReference = BufferOutputReference.GetBuffer(N);

    std::default_random_engine generator(static_cast<unsigned>(N + (IsSigned ? 1000 : 2000)));
    std::uniform_real_distribution<float> scale_gen(0.01f, 0.5f);
    float Scale = scale_gen(generator);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (size_t i = 0; i < packed_bytes; ++i) {
      Input[i] = static_cast<uint8_t>(byte_dist(generator));
    }

    if constexpr (IsSigned) {
      std::uniform_int_distribution<int> zp_dist(-8, 7);
      int8_t ZeroPoint = static_cast<int8_t>(zp_dist(generator));
      for (size_t n = 0; n < N; ++n) {
        uint8_t byte = Input[n >> 1];
        int8_t nibble = (n & 1) ? static_cast<int8_t>(static_cast<int8_t>(byte) >> 4)
                                : static_cast<int8_t>(static_cast<int8_t>(byte << 4) >> 4);
        OutputReference[n] = static_cast<float>(static_cast<int32_t>(nibble) - static_cast<int32_t>(ZeroPoint)) * Scale;
      }
      MlasDequantizeLinearS4(Input, Output, N, Scale, ZeroPoint);
    } else {
      std::uniform_int_distribution<int> zp_dist(0, 15);
      uint8_t ZeroPoint = static_cast<uint8_t>(zp_dist(generator));
      for (size_t n = 0; n < N; ++n) {
        uint8_t byte = Input[n >> 1];
        uint8_t nibble = (n & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0Fu);
        OutputReference[n] = static_cast<float>(static_cast<int32_t>(nibble) - static_cast<int32_t>(ZeroPoint)) * Scale;
      }
      MlasDequantizeLinearU4(Input, Output, N, Scale, ZeroPoint);
    }

    for (size_t n = 0; n < N; ++n) {
      ASSERT_EQ(Output[n], OutputReference[n]) << ", size=" << N << ", index=" << n;
    }
  }

 public:
  static const char* GetTestSuiteName() {
    return IsSigned ? "DequantizeLinearS4" : "DequantizeLinearU4";
  }

  void ExecuteShort(void) override {
    for (size_t n = 1; n <= 512; n++) {
      Test(n);
    }
  }
};

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  size_t count = 0;
  if (is_short_execute) {
    count += MlasDirectShortExecuteTests<MlasDequantizeLinearTest<int8_t>>::RegisterShortExecute();
    count += MlasDirectShortExecuteTests<MlasDequantizeLinearTest<uint8_t>>::RegisterShortExecute();
    count += MlasDirectShortExecuteTests<MlasDequantizeLinearTest<int16_t>>::RegisterShortExecute();
    count += MlasDirectShortExecuteTests<MlasDequantizeLinearTest<uint16_t>>::RegisterShortExecute();
    count += MlasDirectShortExecuteTests<MlasDequantizeLinear4BitTest<true>>::RegisterShortExecute();
    count += MlasDirectShortExecuteTests<MlasDequantizeLinear4BitTest<false>>::RegisterShortExecute();
  }
  return count;
});
